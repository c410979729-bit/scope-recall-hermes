"""Client token sealing (Windows DPAPI / POSIX 0o600) and remote client config validation."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import subprocess
import urllib.parse
from pathlib import Path
from typing import Any

from ...core.entry_control import current_account_pin
from ...core.file_lock import advisory_file_lock
from ...host_registry import REMOTE_HOSTS as HOSTS

_DPAPI_PREFIX = bytes.fromhex("01000000d08c9ddf0115d1118c7a00c04fc297eb")
_CRYPTPROTECT_UI_FORBIDDEN = 0x1


class RemoteClientError(ValueError):
    pass


def _dpapi_transform(raw: bytes, entropy: str | None, *, protect: bool) -> bytes:
    """Seal or unseal bytes under the current Windows account's DPAPI key without UI prompts."""
    if os.name != "nt":
        raise OSError("Windows DPAPI token files require Windows")
    import ctypes
    from ctypes import wintypes

    class _DataBlob(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]

    in_buf = (ctypes.c_ubyte * len(raw)).from_buffer_copy(raw)
    in_blob = _DataBlob(len(raw), in_buf)
    out_blob = _DataBlob()
    ent_ptr = None
    if entropy is not None:
        ent_bytes = entropy.encode("utf-8")
        ent_buf = (ctypes.c_ubyte * len(ent_bytes)).from_buffer_copy(ent_bytes)
        ent_blob = _DataBlob(len(ent_bytes), ent_buf)
        ent_ptr = ctypes.byref(ent_blob)
    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    try:
        if protect:
            crypt32.CryptProtectData.argtypes = [
                ctypes.POINTER(_DataBlob),
                wintypes.LPCWSTR,
                ctypes.POINTER(_DataBlob),
                ctypes.c_void_p,
                ctypes.c_void_p,
                wintypes.DWORD,
                ctypes.POINTER(_DataBlob),
            ]
            crypt32.CryptProtectData.restype = wintypes.BOOL
            ok = crypt32.CryptProtectData(
                ctypes.byref(in_blob), None, ent_ptr, None, None, _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out_blob)
            )
        else:
            crypt32.CryptUnprotectData.argtypes = [
                ctypes.POINTER(_DataBlob),
                ctypes.c_void_p,
                ctypes.POINTER(_DataBlob),
                ctypes.c_void_p,
                ctypes.c_void_p,
                wintypes.DWORD,
                ctypes.POINTER(_DataBlob),
            ]
            crypt32.CryptUnprotectData.restype = wintypes.BOOL
            ok = crypt32.CryptUnprotectData(
                ctypes.byref(in_blob), None, ent_ptr, None, None, _CRYPTPROTECT_UI_FORBIDDEN, ctypes.byref(out_blob)
            )
        if not ok:
            raise OSError(ctypes.get_last_error(), "Windows DPAPI token operation failed")
        return ctypes.string_at(out_blob.pbData, out_blob.cbData) if out_blob.cbData else b""
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))


def read_token(config: dict[str, Any]) -> str:
    """Read a plaintext or Windows DPAPI-sealed bearer token file, raising OSError when unreadable."""
    path: Path = config["token_file"]
    raw = path.read_bytes()
    entropy = config.get("token_dpapi_entropy")
    if entropy is not None or path.suffix.lower() == ".dpapi" or raw.startswith(_DPAPI_PREFIX):
        raw = _dpapi_transform(raw, entropy, protect=False)
    try:
        return raw.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise OSError("unreadable bearer token encoding") from exc


def absolute_path(value: object, field: str) -> Path:
    if type(value) is not str or not value.strip():
        raise RemoteClientError(f"{field} must be an absolute path")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise RemoteClientError(f"{field} must be an absolute path")
    return path


def load_client_config(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RemoteClientError(f"unreadable client config {path}") from exc
    if not isinstance(raw, dict) or raw.get("host") not in HOSTS:
        raise RemoteClientError(f"client config needs host: {', '.join(HOSTS)}")
    url = raw.get("url")
    if (
        type(url) is not str
        or urllib.parse.urlsplit(url).scheme not in ("http", "https")
        or not urllib.parse.urlsplit(url).hostname
    ):
        raise RemoteClientError("client config needs the server's url")
    entropy = raw.get("token_dpapi_entropy")
    if entropy is not None and (type(entropy) is not str or not entropy):
        raise RemoteClientError("token_dpapi_entropy must be a non-empty string")
    result: dict[str, Any] = {
        "url": url.rstrip("/"),
        "host": raw["host"],
        "token_file": absolute_path(raw.get("token_file"), "token_file"),
        "state_dir": absolute_path(raw.get("state_dir"), "state_dir"),
        "config": path,
    }
    if entropy is not None:
        result["token_dpapi_entropy"] = entropy
    return result


def make_token(config: dict[str, Any]) -> str:
    """Create the entry's token here if there is none, readable by this user only; return its SHA-256."""
    path = config["token_file"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with advisory_file_lock(path.with_name(path.name + ".lock"), timeout_seconds=2.0):
            if not path.exists():
                _publish_token(path, config.get("token_dpapi_entropy"))
    return hashlib.sha256(read_token(config).encode("utf-8")).hexdigest()


def _publish_token(path: Path, entropy: str | None) -> None:
    """Set the creation ACL before a credential reaches disk."""
    raw = secrets.token_urlsafe(32).encode("utf-8")
    if entropy is not None or path.suffix.lower() == ".dpapi":
        raw = _dpapi_transform(raw, entropy, protect=True)
    pending = path.with_name(f".{path.name}.{secrets.token_hex(8)}.tmp")
    with pending.open("xb"):
        pass
    try:
        if os.name == "nt":
            # The authenticated process identity survives launchers that omit
            # environment variables or use a different display name.
            sid = current_account_pin().removeprefix("sid:")
            subprocess.run(
                ["icacls", str(pending), "/inheritance:r", "/grant:r", f"*{sid}:F", "*S-1-5-18:F"],
                check=True,
                capture_output=True,
            )
        else:
            pending.chmod(0o600)
        with pending.open("wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


__all__ = [
    "HOSTS",
    "RemoteClientError",
    "_CRYPTPROTECT_UI_FORBIDDEN",
    "_DPAPI_PREFIX",
    "_dpapi_transform",
    "_publish_token",
    "absolute_path",
    "load_client_config",
    "make_token",
    "read_token",
]
