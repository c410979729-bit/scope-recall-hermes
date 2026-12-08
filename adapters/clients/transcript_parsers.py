"""Stateless per-host transcript line parsers, record-path validators, and wire codecs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from ...core.capture_filters import without_private
from .boundary import host_prompt, is_task_notification, person_text, without_lone_surrogates, workbuddy_record_words


@dataclass(frozen=True)
class Said:
    """One visible message and its host identity, if the record supplies one."""

    entry_id: str
    role: str
    text: str
    occurred_at: str
    prompt_id: str | None = None
    cwd: str | None = None
    private_spans_removed: int = 0
    native_occurrence: bool = False
    native_occurred_at: str | None = None


def _human(origin: object) -> bool:
    return isinstance(origin, dict) and origin.get("kind") == "human"


def _text(value: object) -> str:
    if isinstance(value, str):
        return value
    if not isinstance(value, list):
        return ""
    return "\n".join(
        block["text"]
        for block in value
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str)
    )


def _stamp(value: object) -> str | None:
    if type(value) is not str:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        return None
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def said(row: object) -> Said | None:
    """What one record entry shows being said, or None for everything else."""
    if not isinstance(row, dict) or row.get("isSidechain") or row.get("isMeta") or row.get("isCompactSummary"):
        return None
    entry_id, occurred_at = row.get("uuid"), _stamp(row.get("timestamp"))
    if type(entry_id) is not str or not entry_id.strip() or len(entry_id) > 100 or occurred_at is None:
        return None
    message = row.get("message") if isinstance(row.get("message"), dict) else {}
    spoken = _spoken(row, message)
    if spoken is None:
        return None
    role, text = spoken
    if not text.strip():
        return None
    # Half of a broken emoji is kept as U+FFFD, with the rest of the message (``boundary.without_lone_surrogates``);
    # skipping the line would lose the message.  An entry id that cannot be encoded still skips its line.
    text = without_lone_surrogates(text)
    try:
        entry_id.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return Said(entry_id.strip(), role, text, occurred_at, _prompt_id(row) if role == "user" else None)


def _spoken(row: dict, message) -> tuple[str, str] | None:
    """Who speaks in a record entry, and the words: a person's message, a message they queued while a turn was
    running, or the model's answer; None for every other entry."""
    kind = row.get("type")
    if kind == "user" and _human(row.get("origin")) and message.get("role") == "user":
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "tool_result" for block in content
        ):
            return None
        return "user", _text(content)
    if kind == "attachment":
        # A message the person sent while a turn was running reaches the model as a queued command.
        raw_attachment = row.get("attachment")
        attachment = raw_attachment if isinstance(raw_attachment, dict) else {}
        if (
            attachment.get("type") != "queued_command"
            or attachment.get("commandMode") != "prompt"
            or not _human(attachment.get("origin"))
        ):
            return None
        return "user", _text(attachment.get("prompt"))
    if kind == "assistant" and message.get("role") == "assistant":
        if row.get("isApiErrorMessage") or message.get("model") == "<synthetic>":
            return None
        return "assistant", _text(message.get("content"))
    return None


def _prompt_id(row: dict) -> str | None:
    """The prompt id of a person's message, when it is one the store can bind."""
    prompt_id = row.get("promptId")
    if type(prompt_id) is not str or not prompt_id.strip() or len(prompt_id) > 240:
        return None
    try:
        prompt_id.encode("utf-8")
    except UnicodeEncodeError:
        # An id the store cannot bind would stop every later read at this line; the message is still
        # matched by its words and moment.
        return None
    return prompt_id.strip()


def _has_codex_user_provenance(payload: dict) -> bool:
    """Return True when Codex metadata explicitly marks at least one content item as user-authored."""
    passthrough = payload.get("internal_chat_message_metadata_passthrough")
    if not isinstance(passthrough, dict):
        return False
    kinds = passthrough.get("content_item_kinds")
    if isinstance(kinds, list) and any(type(k) is str and k.startswith("user.") for k in kinds):
        return True
    meta = passthrough.get("content_item_metadata")
    return bool(
        isinstance(meta, list)
        and any(
            isinstance(item, dict)
            and isinstance(item.get("provenance"), dict)
            and item["provenance"].get("type") == "user"
            for item in meta
        )
    )


def _is_codex_harness_envelope(payload: dict) -> bool:
    """Return True when Codex metadata marks every content item in a user message as harness/instructions."""
    passthrough = payload.get("internal_chat_message_metadata_passthrough")
    if not isinstance(passthrough, dict):
        return False
    kinds = passthrough.get("content_item_kinds")
    if isinstance(kinds, list) and kinds and all(type(k) is str and not k.startswith("user.") for k in kinds):
        return True
    meta = passthrough.get("content_item_metadata")
    return bool(
        isinstance(meta, list)
        and meta
        and all(
            isinstance(item, dict)
            and isinstance(item.get("provenance"), dict)
            and item["provenance"].get("type") != "user"
            for item in meta
        )
    )


def _codex_message_text(blocks: list, role: str, payload: dict) -> str:
    """Extract visible speaker text, excluding harness/instruction items injected into Codex user messages."""
    passthrough = payload.get("internal_chat_message_metadata_passthrough") if role == "user" else None
    raw_kinds = passthrough.get("content_item_kinds") if isinstance(passthrough, dict) else None
    kinds = raw_kinds if isinstance(raw_kinds, list) and len(raw_kinds) == len(blocks) else None
    raw_meta = passthrough.get("content_item_metadata") if isinstance(passthrough, dict) else None
    meta = raw_meta if isinstance(raw_meta, list) and len(raw_meta) == len(blocks) else None
    parts: list[str] = []
    for idx, block in enumerate(blocks):
        if (
            not isinstance(block, dict)
            or block.get("type") not in ("input_text", "output_text")
            or type(block.get("text")) is not str
        ):
            continue
        if kinds is not None and (type(kinds[idx]) is not str or not kinds[idx].startswith("user.")):
            continue
        if meta is not None:
            prov = meta[idx].get("provenance") if isinstance(meta[idx], dict) else None
            if isinstance(prov, dict) and prov.get("type") != "user":
                continue
        parts.append(block["text"])
    return "\n".join(parts)


def codex_said(row: object) -> Said | None:
    """Read only visible response-item messages from a Codex rollout.

    event_msg repeats those messages and is deliberately ignored. Developer instructions, reasoning and function
    calls are not visible speaker evidence. The byte offset supplies an identity where the rollout omits one.
    """
    from ..host_profiles import (
        host_prompt,
        is_codex_suggestions_prompt,
        is_codex_suggestions_reply,
        strip_codex_citations,
    )

    if not isinstance(row, dict) or row.get("type") != "response_item":
        return None
    payload = row.get("payload")
    stamp = _stamp(row.get("timestamp"))
    if not isinstance(payload, dict) or payload.get("type") != "message" or stamp is None:
        return None
    role = payload.get("role")
    if role not in ("user", "assistant") or (role == "user" and _is_codex_harness_envelope(payload)):
        return None
    if role == "assistant" and payload.get("channel") not in (None, "final", "commentary"):
        return None
    blocks = payload.get("content")
    if not isinstance(blocks, list):
        return None
    text = _codex_message_text(blocks, role, payload)
    if role == "assistant":
        text = strip_codex_citations(text)
    has_user_prov = role == "user" and _has_codex_user_provenance(payload)
    if (
        not text.strip()
        or (role == "user" and is_codex_suggestions_prompt(text))
        or (role == "user" and not has_user_prov and host_prompt("codex", text))
        or (role == "assistant" and is_codex_suggestions_reply(text))
    ):
        return None
    entry = payload.get("id") or row.get("id")
    if type(entry) is not str or not entry.strip() or len(entry) > 100:
        entry = "rollout:" + hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    native = codex_user_occurrence(row) if role == "user" else None
    return (
        Said(entry, role, text, stamp, native_occurrence=True)
        if native is not None
        else Said(entry, role, without_lone_surrogates(text), stamp)
    )


def codex_user_occurrence(row) -> tuple[str, str, str, int, int, str] | None:
    """Read the supported retained user record strictly; unknown provenance grants nothing.

    The wire message id and retained revision identify an occurrence even when
    its text repeats. Native transcript layouts are not a stable host API.
    """
    if not isinstance(row, dict) or row.get("type") != "response_item":
        return None
    payload, meta = row.get("payload"), row.get("metadata")
    if not isinstance(payload, dict) or not isinstance(meta, dict):
        return None
    retained = meta.get("retained_source")
    if (
        not isinstance(retained, dict)
        or retained.get("complete") is not True
        or meta.get("client_authored") is not False
    ):
        return None
    identity = retained.get("id")
    passthrough = payload.get("internal_chat_message_metadata_passthrough")
    if not isinstance(identity, dict) or not isinstance(passthrough, dict):
        return None
    message, revision, turn = payload.get("id"), retained.get("revision"), passthrough.get("turn_id")
    if any(type(value) is not str or not value or len(value) > 240 for value in (message, revision, turn)):
        return None
    sequence, order = meta.get("history_sequence"), meta.get("user_input_order")
    blocks, kinds, provenance = (
        payload.get("content"),
        passthrough.get("content_item_kinds"),
        passthrough.get("content_item_metadata"),
    )
    if (
        payload.get("type") != "message"
        or payload.get("role") != "user"
        or identity != dict(message_id=message, turn_id=turn, role="user")
        or type(sequence) is not int
        or sequence < 1
        or type(order) is not int
        or order < 0
        or not isinstance(blocks, list)
        or not blocks
        or kinds != ["user.text"] * len(blocks)
        or not isinstance(provenance, list)
        or len(provenance) != len(blocks)
        or any(not isinstance(item, dict) or item.get("provenance") != {"type": "user"} for item in provenance)
        or meta.get("mcp_attribution") != {"status": "none"}
        or any(
            not isinstance(block, dict) or block.get("type") != "input_text" or type(block.get("text")) is not str
            for block in blocks
        )
    ):
        return None
    text = "\n".join(block["text"] for block in blocks)
    if not text or len(text) > 8192:
        return None
    return cast(str, message), cast(str, revision), cast(str, turn), sequence, order, text


def codex_openers(rows):
    """Map each turn's first native user boundary to its wire message id.

    Input order is not assumed to restart at zero. An incomplete first user
    boundary prevents a later steer from taking the opening hook's identity.
    Harness-injected instruction/context items precede the opening user prompt
    and are ignored so they do not shadow the real turn opener.
    """
    from ..host_profiles import host_prompt

    first = {}
    for row in rows:
        if not isinstance(row, dict) or row.get("type") != "response_item":
            continue
        payload = row.get("payload", {})
        if not isinstance(payload, dict):
            continue
        passthrough = payload.get("internal_chat_message_metadata_passthrough", {})
        turn = passthrough.get("turn_id") if isinstance(passthrough, dict) else None
        if payload.get("role") != "user" or type(turn) is not str or not turn or turn in first:
            continue
        if _is_codex_harness_envelope(payload):
            continue
        occurrence = codex_user_occurrence(row)
        if occurrence is None and not _has_codex_user_provenance(payload):
            blocks = payload.get("content")
            if isinstance(blocks, list):
                raw = _codex_message_text(blocks, "user", payload)
                if raw.strip() and host_prompt("codex", raw):
                    continue
        first[turn] = occurrence[0] if occurrence is not None else None
    return {message: turn for turn, message in first.items() if message is not None}


def _read_metadata_line(
    stream, max_bytes: int = 65536, budget_left: int = 16 * 1024 * 1024
) -> tuple[bytes | None, int]:
    """Read one JSONL line up to ``max_bytes``; skip oversize lines cleanly to their newline within ``budget_left``."""
    line = stream.readline(min(max_bytes + 1, budget_left + 1))
    if not line:
        return None, 0
    consumed = len(line)
    if consumed <= max_bytes:
        return line.lstrip(b"\xef\xbb\xbf"), consumed
    if line.endswith(b"\n"):
        return None, consumed
    while consumed < budget_left:
        chunk = stream.readline(min(65536, budget_left - consumed))
        if not chunk:
            break
        consumed += len(chunk)
        if chunk.endswith(b"\n"):
            break
    return None, consumed


def codex_record_path(value: object, session_id: str) -> Path | None:
    """Accept an absolute rollout only when its own session metadata agrees with the hook."""
    if type(value) is not str:
        return None
    path = Path(value)
    if not path.is_absolute() or not path.is_file() or path.suffix != ".jsonl":
        return None
    try:
        with path.open("rb") as stream:
            consumed = 0
            while consumed < 16 * 1024 * 1024:
                line, step = _read_metadata_line(stream, max_bytes=262144, budget_left=16 * 1024 * 1024 - consumed)
                if not step:
                    break
                consumed += step
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                payload = row.get("payload", {})
                if row.get("type") == "session_meta" and isinstance(payload, dict) and payload.get("id") == session_id:
                    return path
                if row.get("type") == "session_meta":
                    return None
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _milliseconds(value: object) -> str | None:
    """A WorkBuddy record's moment, milliseconds since the epoch (an ISO time is taken as well)."""
    if type(value) is str:
        return _stamp(value)
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        return None
    try:
        moment = datetime.fromtimestamp(value / 1000, UTC)
    except (OverflowError, OSError, ValueError):
        return None
    return moment.isoformat().replace("+00:00", "Z")


#: The content blocks that carry each side's words in a WorkBuddy record.
_WORKBUDDY_BLOCKS = {"user": "input_text", "assistant": "output_text"}
#: How much of a WorkBuddy record's end a Stop reads for the model's last message (``workbuddy_error_reply``).
_TAIL_BYTES = 256 * 1024


def _workbuddy_error(provider: dict) -> str | None:
    """The message of the error a WorkBuddy model message carries (``providerData.error``), if any."""
    error = provider.get("error")
    message = error.get("message") if isinstance(error, dict) else None
    return message.strip() if type(message) is str and message.strip() else None


def _error_words(text: str, error: str | None) -> bool:
    """Whether ``text`` is the error's message, whitespace aside: WorkBuddy hands its hooks copies with the line breaks
    taken out, and the rest of its matching ignores whitespace as well (``handler._words``)."""
    return error is not None and "".join(text.split()) == "".join(error.split())


def _workbuddy_internal(provider) -> bool:
    """Whether WorkBuddy marked a user message as its own (a meta note, or the compaction's internal prompt)."""
    return provider.get("isMeta") is True or provider.get("isCompactInternal") is True


def _workbuddy_blocks(content, kind) -> list | None:
    """A message's text blocks of one kind (a string is one block); None for any other content."""
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == kind and isinstance(block.get("text"), str)
        ]
    return None


def workbuddy_said(row: object) -> Said | None:
    """What one line of a WorkBuddy session record shows being said, or None for everything else.

    The person's words are the ``<user_query>`` blocks of a user message (``boundary.workbuddy_record_words``); a user
    message without one is not the person's.  The model's blocks are joined as WorkBuddy joins them for the Stop
    hook's ``last_assistant_message``."""
    if not isinstance(row, dict) or row.get("type") != "message":
        return None
    role = row.get("role")
    kind = _WORKBUDDY_BLOCKS.get(role) if type(role) is str else None
    entry_id, occurred_at = row.get("id"), _milliseconds(row.get("timestamp"))
    if kind is None or type(entry_id) is not str or not entry_id.strip() or len(entry_id) > 100 or occurred_at is None:
        return None
    raw_provider = row.get("providerData")
    provider = raw_provider if isinstance(raw_provider, dict) else {}
    if role == "user" and _workbuddy_internal(provider):
        return None
    blocks = _workbuddy_blocks(row.get("content"), kind)
    if blocks is None:
        return None
    text = "".join(blocks) if role == "assistant" else workbuddy_record_words("\n".join(blocks))
    if not text.strip() or (role == "user" and is_task_notification(text)):
        return None
    if role == "assistant" and _error_words(text, _workbuddy_error(provider)):
        # An application error notice can occupy the reply field. Its status text does not attest an assistant message.
        return None
    text = without_lone_surrogates(text)
    try:
        entry_id.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return Said(entry_id.strip(), cast(str, role), text, occurred_at)


def workbuddy_error_reply(path: Path, reply: str) -> bool:
    """Whether a Stop's ``last_assistant_message`` is an error WorkBuddy showed in place of a reply: the model's last
    message in the record carries an error whose message is these words (``workbuddy_said`` skips that message).  A
    record that cannot be read, or whose last model message carries none, says no."""
    if not reply.strip():
        return False
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            handle.seek(max(0, size - _TAIL_BYTES))
            tail = handle.read()
    except OSError:
        return False
    for raw in reversed(tail.splitlines()):
        try:
            row = json.loads(raw.decode("utf-8-sig"))  # a record's first line may carry a BOM
        except (UnicodeError, ValueError, RecursionError):
            continue  # the cut first line of the tail, or a line being written
        if isinstance(row, dict) and row.get("type") == "message" and row.get("role") == "assistant":
            raw_provider = row.get("providerData")
            provider = raw_provider if isinstance(raw_provider, dict) else {}
            return _error_words(reply, _workbuddy_error(provider))
    return False


#: The most of dsh's messages one Stop takes; its plugin sends the rest with a later one.
_DSH_LINES = 500


def dsh_lines(value: object) -> list[tuple[int, Said | None]]:
    """The messages dsh's plugin sends with a Stop (``distribution/dsh``), as a remote client's record lines.

    dsh keeps no record a hook can read (its session log is compressed), so the plugin keeps each turn's messages
    itself and sends them: ``{"id", "role", "text", "time"}``, ``time`` in milliseconds. Each is a line numbered from 1;
    one that is not such a message is a line that shows nothing, still counted, so the plugin drops it with the rest."""
    if not isinstance(value, list):
        return []
    return [(index, _dsh_said(row)) for index, row in enumerate(value[:_DSH_LINES], start=1)]


def _dsh_said(row: object) -> Said | None:
    if not isinstance(row, dict):
        return None
    entry_id, role, text = row.get("id"), row.get("role"), row.get("text")
    occurred_at = _milliseconds(row.get("time"))
    if (
        type(entry_id) is not str
        or not entry_id.strip()
        or len(entry_id) > 100
        or role not in ("user", "assistant")
        or type(text) is not str
        or not text.strip()
        or occurred_at is None
    ):
        return None
    try:
        entry_id.encode("utf-8")
    except UnicodeEncodeError:
        return None
    removed = row.get("private_spans_removed", 0)
    if type(removed) is not int or not 0 <= removed <= 1000000:
        return None
    return Said(entry_id.strip(), role, without_lone_surrogates(text), occurred_at, private_spans_removed=removed)


def workbuddy_session(path: Path) -> str | None:
    """Read the first message's attested session ID under a byte limit; filenames do not attest identity."""
    try:
        with path.open("rb") as stream:
            consumed = 0
            while consumed < 16 * 1024 * 1024:
                line, step = _read_metadata_line(stream, max_bytes=262144, budget_left=16 * 1024 * 1024 - consumed)
                if not step:
                    return None
                consumed += step
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("type") == "message":
                    session = row.get("sessionId")
                    return session if type(session) is str and session.strip() and len(session) <= 240 else None
    except (OSError, ValueError):
        pass
    return None


#: The longest message a client on another machine may send in one read (characters).
WIRE_TEXT_LIMIT = 1_000_000


def said_to_wire(entry: Said) -> dict[str, object]:
    """One message, as a client on another machine sends it to its entry's server."""
    text, count = without_private(entry.text)
    return {
        "entry_id": entry.entry_id,
        "role": entry.role,
        "text": text,
        **(
            {"private_spans_removed": count + entry.private_spans_removed}
            if count or entry.private_spans_removed
            else {}
        ),
        "occurred_at": entry.occurred_at,
        "prompt_id": entry.prompt_id,
        **({"cwd": entry.cwd} if entry.cwd is not None else {}),
    }


def said_from_wire(value: object) -> Said | None:
    """The message a client sent, held to what ``said`` itself would have produced, or None."""
    if not isinstance(value, dict):
        return None
    entry_id, role, text = value.get("entry_id"), value.get("role"), value.get("text")
    occurred_at, prompt_id = _stamp(value.get("occurred_at")), value.get("prompt_id")
    if (
        type(entry_id) is not str
        or not entry_id.strip()
        or len(entry_id) > 100
        or role not in ("user", "assistant")
        or type(text) is not str
        or not text.strip()
        or len(text) > WIRE_TEXT_LIMIT
        or occurred_at is None
    ):
        return None
    if prompt_id is not None and (
        role != "user" or type(prompt_id) is not str or not prompt_id.strip() or len(prompt_id) > 240
    ):
        return None
    text = without_lone_surrogates(text)
    try:
        entry_id.encode("utf-8")
        if prompt_id is not None:
            prompt_id.encode("utf-8")
    except UnicodeEncodeError:
        return None
    directory = value.get("cwd")
    directory = directory if type(directory) is str and 0 < len(directory) <= 8192 else None
    removed = value.get("private_spans_removed", 0)
    if type(removed) is not int or not 0 <= removed <= 1000000:
        return None
    return Said(entry_id.strip(), role, text, occurred_at, prompt_id.strip() if prompt_id else None, directory, removed)


_ANTIGRAVITY_ROLES = {("USER_INPUT", "USER_EXPLICIT"): "user", ("PLANNER_RESPONSE", "MODEL"): "assistant"}
_AGY_USER_OPEN = "<USER_REQUEST>\n"
_AGY_USER_END = "\n</USER_REQUEST>\n<ADDITIONAL_METADATA>"
_AGY_RECORD_FILES = {"transcript_full.jsonl", "transcript.jsonl"}


def _antigravity_role(row: dict) -> str | None:
    event_type, source = row.get("type"), row.get("source")
    if isinstance(event_type, str) and isinstance(source, str):
        return _ANTIGRAVITY_ROLES.get((event_type, source))
    return None


def _antigravity_person_text(text: str) -> str | None:
    # The full transcript's envelope is a host serialization, not general XML.
    # Keep the user's whitespace; refuse ambiguous boundaries rather than strip arbitrary tags.
    if not text.startswith("<USER_REQUEST>"):
        return text
    if not text.startswith(_AGY_USER_OPEN) or text.count(_AGY_USER_END) != 1:
        return None
    return text[len(_AGY_USER_OPEN) :].partition(_AGY_USER_END)[0]


def antigravity_said(row: object) -> Said | None:
    """Accept complete native visible steps; a step index identifies an occurrence, not its words."""
    if not isinstance(row, dict) or row.get("status") != "DONE":
        return None
    index, text, stamp = row.get("step_index"), row.get("content"), _stamp(row.get("created_at"))
    truncated = row.get("truncated_fields", [])
    if (
        type(index) is not int
        or not 0 <= index < 2**63
        or type(text) is not str
        or not text.strip()
        or stamp is None
        or not isinstance(truncated, list)
        or "content" in truncated
    ):
        return None
    role = _antigravity_role(row)
    if role is None:
        return None
    if role == "user":
        text = _antigravity_person_text(text)
        if text is None or not text.strip():
            return None
    identity = f"step:{index}"
    return Said(identity, role, without_lone_surrogates(text), stamp, identity if role == "user" else None)


def antigravity_record_path(value: object, session_id: str) -> Path | None:
    """Require the native conversation directory; no last-record or filename-only fallback."""
    from uuid import UUID

    try:
        if str(UUID(session_id)) != session_id:
            return None
    except (ValueError, TypeError, AttributeError):
        return None
    if type(value) is not str:
        return None
    path = Path(value)
    if path.name not in _AGY_RECORD_FILES:
        return None
    suffix = (session_id, ".system_generated", "logs", path.name)
    if not path.is_absolute() or path.parts[-4:] != suffix or not path.is_file():
        return None
    # A link to another conversation must not inherit the claimed directory's identity.
    return path if path.resolve().parts[-4:] == suffix else None


#: Non-text content parts that MiniMax Code's transcript serializer flattens into ``type: "text"`` via JSON.stringify.
_MINIMAX_SERIALIZED_PART_TYPES = frozenset(
    {"thinking", "redacted_thinking", "reasoning", "toolCall", "tool_use", "tool_result"}
)
#: Placeholder MiniMax Code's transcript serializer emits in place of image parts (``[image omitted: <mime>]``).
_MINIMAX_IMAGE_OMITTED = re.compile(r"\[image omitted: [A-Za-z0-9.+-]+/[A-Za-z0-9.+-]+\]")


def is_minimax_serialized_non_text_part(text: str) -> bool:
    """Return True when ``text`` is a JSON-serialized non-text content part emitted by MiniMax Code."""
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        parsed = json.loads(stripped)
    except (ValueError, RecursionError):
        return False
    return isinstance(parsed, dict) and parsed.get("type") in _MINIMAX_SERIALIZED_PART_TYPES


def _is_minimax_synthetic_text_block(text: str) -> bool:
    return is_minimax_serialized_non_text_part(text) or bool(_MINIMAX_IMAGE_OMITTED.fullmatch(text.strip()))


def _minimax_visible_text(value: object) -> str:
    """Extract visible text from MiniMax Code blocks, dropping empty, serialized non-text and image placeholders."""
    if isinstance(value, str):
        return "" if _is_minimax_synthetic_text_block(value) else value
    if not isinstance(value, list):
        return ""
    return "\n".join(
        block["text"]
        for block in value
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
        and block["text"].strip()
        and not _is_minimax_synthetic_text_block(block["text"])
    )


def _minimax_spoken(row: dict, message: dict) -> tuple[str, str] | None:
    """Extract visible speaker and text from a MiniMax Code ``.compatible.jsonl`` row."""
    kind = row.get("type")
    if kind == "user" and message.get("role") == "user":
        if row.get("toolUseResult") is not None:
            return None
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(block, dict) and block.get("type") == "tool_result" for block in content
        ):
            return None
        # Strip host-injected reminders, PTC preambles and <plugin-hook-context> before notice checks or remote upload.
        text = person_text("minimax-code", _minimax_visible_text(content))
        return None if host_prompt("minimax-code", text) else ("user", text)
    if kind == "assistant" and message.get("role") == "assistant":
        if row.get("isApiErrorMessage") or message.get("model") == "<synthetic>":
            return None
        return "assistant", _minimax_visible_text(message.get("content"))
    return None


def minimax_code_said(row: object) -> Said | None:
    """What one MiniMax Code ``.compatible.jsonl`` row shows being said, or None for tool/system rows.

    MiniMax Code's compatible projection omits ``origin`` on user messages and encodes tool outputs as
    ``type == "user"`` rows carrying ``toolUseResult`` and ``tool_result`` blocks.
    """
    if not isinstance(row, dict) or row.get("isSidechain") or row.get("isMeta") or row.get("isCompactSummary"):
        return None
    entry_id, occurred_at = row.get("uuid"), _stamp(row.get("timestamp"))
    if type(entry_id) is not str or not entry_id.strip() or len(entry_id) > 100 or occurred_at is None:
        return None
    raw_message = row.get("message")
    spoken = _minimax_spoken(row, raw_message if isinstance(raw_message, dict) else {})
    if spoken is None:
        return None
    role, text = spoken
    if not text.strip():
        return None
    text = without_lone_surrogates(text)
    try:
        entry_id.encode("utf-8")
    except UnicodeEncodeError:
        return None
    return Said(entry_id.strip(), role, text, occurred_at, _prompt_id(row) if role == "user" else None)


def minimax_code_record_path(value: object, session_id: str) -> Path | None:
    """Validate MiniMax Code's hashed ``<sha256(session_id)[:32]>.compatible.jsonl`` transcript path."""
    if type(value) is not str or not value.strip() or type(session_id) is not str or not session_id.strip():
        return None
    clean_session = session_id.strip()
    try:
        expected = f"{hashlib.sha256(clean_session.encode('utf-8')).hexdigest()[:32]}.compatible.jsonl"
        path = Path(value)
        if not path.is_absolute() or path.name != expected or not path.is_file():
            return None
        resolved = path.resolve()
    except (OSError, UnicodeEncodeError, ValueError):
        return None
    # A link to another session's transcript must not inherit this session's hashed filename.
    return resolved if resolved.name == expected else None
