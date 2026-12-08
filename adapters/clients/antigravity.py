"""Antigravity's native wire format translated to the shared hook contract.

Only a complete native user occurrence supplies prompt identity. The latest
input string alone is not evidence, and none of these fields bind a model tool
call to a human authorization. Unknown layouts therefore grant nothing.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any
from uuid import UUID

from ...core.capture_filters import redact_secret_text
from . import transcript
from .boundary import IN_CONTEXT_FIELD, without_lone_surrogates

EVENTS = {"SessionStart": "SessionStart", "PreInvocation": "UserPromptSubmit", "PostInvocation": "Stop", "Stop": "Stop"}
#: Interactive PreInvocation bounds tail reads so oversized logs never spend the hook budget scanning 16 MiB.
_AGY_PROMPT_SNAPSHOT_MAX_BYTES = 1024 * 1024
_AGY_PROMPT_SNAPSHOT_INITIAL_BYTES = 128 * 1024


def _prompt_snapshot(path: Path, count: int, expected: str) -> tuple[transcript.Said, bool] | None:
    """Stream complete native rows from the tail to match the latest user turn and check whether the model replied."""
    with path.open("rb") as stream:
        size = stream.seek(0, os.SEEK_END)
        if size == 0:
            return None
        floor = max(0, size - transcript.READ_BYTES)
        end = size
        pending = b""
        complete = False
        replied = False
        while end > floor:
            limit = _AGY_PROMPT_SNAPSHOT_INITIAL_BYTES if end == size else _AGY_PROMPT_SNAPSHOT_MAX_BYTES
            start = max(floor, end - limit)
            probe = start == floor and start > 0
            stream.seek(start - int(probe))
            # Only the floor needs a lookbehind. Earlier chunks already carry
            # their first fragment back to the next read.
            at_line_start = stream.read(1) == b"\n" if probe else start == 0
            chunk = stream.read(end - start)
            if end == size:
                if not chunk.endswith(b"\n"):
                    return None
                buf = chunk[:-1]
            else:
                buf = chunk + pending
            parts = buf.split(b"\n")
            if not at_line_start:
                pending = parts[0]
                lines = parts[1:]
            else:
                pending = b""
                lines = parts
            for raw in reversed(lines):
                row = json.loads(raw)
                if not isinstance(row, dict) or type(row.get("step_index")) is not int:
                    return None
                if row["step_index"] == count - 1:
                    complete = row.get("status") == "DONE"
                if row.get("type") == "USER_INPUT":
                    if row["step_index"] >= count:
                        return None
                    latest = transcript.antigravity_said(row)
                    if latest is None or not complete:
                        return None
                    actual_text = without_lone_surrogates(latest.text).replace("\r\n", "\n")
                    expected_text = without_lone_surrogates(expected).replace("\r\n", "\n")
                    return (latest, replied) if actual_text == expected_text else None
                if (row.get("type"), row.get("source"), row.get("status")) == ("PLANNER_RESPONSE", "MODEL", "DONE"):
                    # A resumed run can reset invocationNum even though the model already acted on this user step.
                    replied = True
            end = start
    return None


def _prompt(path: Path, payload: dict[str, Any]) -> tuple[transcript.Said, bool] | None:
    """Give a pending transcript flush a bounded wait, and reread only a changed snapshot."""
    count, expected = payload.get("initialNumSteps"), payload.get("lastUserInput")
    if type(count) is not int or count < 1 or type(expected) is not str or not expected.strip():
        return None
    previous = None
    for delay in (0.0, 0.04, 0.08, 0.12, 0.16, 0.20):
        if delay:
            time.sleep(delay)
        try:
            info = path.stat()
            signature = (info.st_size, info.st_mtime_ns, info.st_ino)
            if signature != previous:
                previous = signature
                found = _prompt_snapshot(path, count, expected)
                if found is not None:
                    return found
        except (OSError, ValueError, RecursionError):
            continue
    return None


def normalize(payload: object, event: str) -> dict[str, Any]:
    """Translate allowlisted fields only; host metadata and tool bodies never enter a remote spool."""
    if not isinstance(payload, dict) or event not in EVENTS:
        return {}
    session = payload.get("conversationId")
    try:
        if type(session) is not str or str(UUID(session)) != session:
            return {}
    except ValueError:
        return {}
    # Delegated tasks are instructions produced by another agent, not a human turn.
    if payload.get("parentConversationId") not in (None, "") or payload.get("rootConversationId") not in (
        None,
        "",
        session,
    ):
        return {}
    if event == "PreInvocation" and (type(payload.get("invocationNum")) is not int or payload["invocationNum"] != 0):
        return {}  # Tool continuations are captured at PostInvocation/Stop without repeating recall.
    result: dict[str, Any] = {"hook_event_name": EVENTS[event], "session_id": session}
    paths = payload.get("workspacePaths")
    if isinstance(paths, list) and len(paths) == 1 and type(paths[0]) is str:
        result["cwd"] = paths[0]
    else:
        result["project_unverified"] = True
    path = transcript.antigravity_record_path(payload.get("transcriptPath"), session)
    if path is not None:
        result["transcript_path"] = str(path)
    if event == "PreInvocation":
        found = _prompt(path, payload) if path is not None else None
        if path is None or found is None or found[1]:
            return {}
        prompt, _replied = found
        result.update(prompt=prompt.text, turn_id=prompt.entry_id, occurred_at=prompt.occurred_at)
        since = transcript.context_since(path, record_format="antigravity")
        if since is not None:
            result[IN_CONTEXT_FIELD] = since
    return result


def normalize_bytes(raw: bytes, event: str) -> bytes:
    """Decode only the hook's bounded input, returning an inert object on invalid JSON."""
    if len(raw) > 65536:
        return b"{}"
    try:
        return json.dumps(normalize(json.loads(raw), event), ensure_ascii=True).encode("ascii")
    except (ValueError, UnicodeError, RecursionError):
        return b"{}"


def scrub_remote(body: dict[str, Any]) -> None:
    """Apply Core's exact-text secret filter before transport; never keep a payload spool."""
    payload = body["payload"]
    payload.pop("transcript_path", None)
    if isinstance(payload.get("prompt"), str):
        payload["prompt"] = redact_secret_text(payload["prompt"])[0]
    record = body.get("record")
    if isinstance(record, dict):
        for _offset, entry in record.get("lines", []):
            if entry is not None:
                entry["text"] = redact_secret_text(entry["text"])[0]


def answer(result: dict[str, Any], event: str) -> dict[str, Any]:
    """Deliver memory only as transient system context, never user input or execution control."""
    if event not in {"SessionStart", "PreInvocation"}:
        return {}
    output = result.get("hookSpecificOutput")
    text = output.get("additionalContext") if isinstance(output, dict) else None
    return {"injectSteps": [{"ephemeralMessage": text}]} if isinstance(text, str) and text else {}
