"""Preserve configuration access before any bytes are copied into a replacement file."""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from pathlib import Path

from .retained_artifacts import extended_path


def preserve_file_access(source: Path, target: Path, *, protect_acl: bool = False) -> None:
    """Keep the source owner and DACL on Windows; restrict POSIX copies to their owner.

    Call this while the target is still empty. Protect the ACL when copying
    to another directory so its inherited permissions cannot widen access.
    Failure must abort the write before any protected content is copied.
    """
    if os.name != "nt":
        os.chmod(target, 0o600)
        return
    api = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    pointer = ctypes.c_void_p
    api.GetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(pointer),
        pointer,
        ctypes.POINTER(pointer),
        pointer,
        ctypes.POINTER(pointer),
    ]
    api.GetNamedSecurityInfoW.restype = wintypes.DWORD
    api.GetSecurityDescriptorControl.argtypes = [pointer, ctypes.POINTER(wintypes.WORD), ctypes.POINTER(wintypes.DWORD)]
    api.GetSecurityDescriptorControl.restype = wintypes.BOOL
    api.SetNamedSecurityInfoW.argtypes = [
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        pointer,
        pointer,
        pointer,
        pointer,
    ]
    api.SetNamedSecurityInfoW.restype = wintypes.DWORD
    api.EqualSid.argtypes = [pointer, pointer]
    api.EqualSid.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [pointer]
    kernel.LocalFree.restype = pointer
    source_text = str(extended_path(source))
    target_text = str(extended_path(target))
    owner, acl, descriptor = pointer(), pointer(), pointer()
    status = api.GetNamedSecurityInfoW(
        ctypes.create_unicode_buffer(source_text),
        1,
        5,
        ctypes.byref(owner),
        None,
        ctypes.byref(acl),
        None,
        ctypes.byref(descriptor),
    )
    if status:
        raise ctypes.WinError(status)
    try:

        def same_owner() -> bool:
            """Compare actual SIDs; an already matching owner needs no WRITE_OWNER permission."""
            target_owner, target_descriptor = pointer(), pointer()
            result = api.GetNamedSecurityInfoW(
                ctypes.create_unicode_buffer(target_text),
                1,
                1,
                ctypes.byref(target_owner),
                None,
                None,
                None,
                ctypes.byref(target_descriptor),
            )
            if result:
                raise ctypes.WinError(result)
            try:
                return bool(api.EqualSid(owner, target_owner))
            finally:
                kernel.LocalFree(target_descriptor)

        control, revision = wintypes.WORD(), wintypes.DWORD()
        if not api.GetSecurityDescriptorControl(descriptor, ctypes.byref(control), ctypes.byref(revision)):
            raise ctypes.WinError(ctypes.get_last_error())
        # Preserve protected versus inherited DACL semantics, not just its ACEs.
        inheritance = 0x80000000 if protect_acl or control.value & 0x1000 else 0x20000000
        flags = 4 if same_owner() else 5
        status = api.SetNamedSecurityInfoW(
            ctypes.create_unicode_buffer(target_text),
            1,
            flags | inheritance,
            owner if flags & 1 else None,
            None,
            acl,
            None,
        )
        if status == 5 and flags & 1 and same_owner():
            status = api.SetNamedSecurityInfoW(
                ctypes.create_unicode_buffer(target_text), 1, 4 | inheritance, None, None, acl, None
            )
        if status:
            raise ctypes.WinError(status)
    finally:
        kernel.LocalFree(descriptor)
