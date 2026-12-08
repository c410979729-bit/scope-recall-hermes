"""Claude Code's session record, read for what the person and the model said on screen.

Claude Code's hooks carry the person's prompt and the model's last message of a turn, not
what the model says while it works, and a hook that cannot write when it runs gets no second
chance.  Claude Code keeps a record of every session, the ``transcript_path`` each hook is
given.  At the end of a turn the lines added since the last read are read here, and the
handler records what they show being said:

* the person's messages, typed or sent while a turn was running: only entries the record
  itself marks as the person's (``origin.kind == "human"``), as the record has them; the
  reminders Claude's desktop app puts in them are taken out where they are stored
  (``record_reader``), so that a client on another machine is held to the same rule;
* the model's visible text, block by block, as it was shown.

Nothing else: no tool calls or results, no compaction summaries, task notifications, command
output or meta entries.  The record's layout is Claude Code's own and not a published
contract, so whatever is not recognised is skipped, never guessed at.

Where a read stopped is kept beside the entry, in ``<home>/scope-recall/transcripts``.  It is
disposable: without it the next read starts from the top, and what the store already holds is
recognised and skipped, so losing it costs time and never a duplicate.

WorkBuddy keeps a record of the same kind (``workbuddy_said``, ``workbuddy_record_path``), one
``message`` line per message: the person's (the ``<user_query>`` blocks of ``input_text``) and the
model's visible text (``output_text`` blocks).  Its other lines (reasoning, tool calls and results,
titles, snapshots) are skipped, and so is a user message WorkBuddy itself added: one marked
``providerData.isMeta``, a notice that a background task finished, or one with no ``<user_query>``
block (a command and its output, a teammate's report, a slash command's expansion).  A model message
whose words are only an error WorkBuddy showed in place of a reply (``providerData.error``) is
skipped as well.

dsh's session log is Zstandard-compressed and its hooks name no record, so its plugin keeps each
turn's messages and sends them with the Stop (``dsh_lines``), as a client on another machine sends
the lines of its own record.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from ...contracts import ContractError
from ...core.backup_primitives import atomic_write
from ...core.private import normalize_project_path
from ..host_profiles import HOSTS, HostProfile
from .transcript_parsers import _AGY_RECORD_FILES as _AGY_RECORD_FILES
from .transcript_parsers import _TAIL_BYTES as _TAIL_BYTES
from .transcript_parsers import WIRE_TEXT_LIMIT as WIRE_TEXT_LIMIT
from .transcript_parsers import Said as Said
from .transcript_parsers import _antigravity_role as _antigravity_role
from .transcript_parsers import _milliseconds as _milliseconds
from .transcript_parsers import _stamp as _stamp
from .transcript_parsers import antigravity_record_path as antigravity_record_path
from .transcript_parsers import antigravity_said as antigravity_said
from .transcript_parsers import codex_openers as codex_openers
from .transcript_parsers import codex_record_path as codex_record_path
from .transcript_parsers import codex_said as codex_said
from .transcript_parsers import codex_user_occurrence as codex_user_occurrence
from .transcript_parsers import dsh_lines as dsh_lines
from .transcript_parsers import is_minimax_serialized_non_text_part as is_minimax_serialized_non_text_part
from .transcript_parsers import minimax_code_record_path as minimax_code_record_path
from .transcript_parsers import minimax_code_said as minimax_code_said
from .transcript_parsers import said as said
from .transcript_parsers import said_from_wire as said_from_wire
from .transcript_parsers import said_to_wire as said_to_wire
from .transcript_parsers import workbuddy_error_reply as workbuddy_error_reply
from .transcript_parsers import workbuddy_said as workbuddy_said
from .transcript_parsers import workbuddy_session as workbuddy_session

#: How much of the record one read goes through.  A long session's first read spans several turns.
READ_BYTES = 16 * 1024 * 1024
#: The record's opening bytes identify it; a record rewritten under the same name starts over.
_HEAD_BYTES = 4096


def workbuddy_projects() -> Path:
    """Where WorkBuddy keeps its session records, one folder per workspace: ``projects`` in the configuration folder
    from ``WORKBUDDY_CONFIG_DIR`` or ``CODEBUDDY_CONFIG_DIR``, or ``~/.workbuddy`` when neither is set."""
    configured = (os.environ.get("WORKBUDDY_CONFIG_DIR") or os.environ.get("CODEBUDDY_CONFIG_DIR") or "").strip()
    base = Path(configured) if configured and Path(configured).is_absolute() else Path.home() / ".workbuddy"
    return base / "projects"


def workbuddy_record_path(
    value: object, session_id: str, *, record_id: str | None = None, projects: Path | None = None
) -> Path | None:
    """A WorkBuddy session's record: the hook's ``transcript_path`` when it is an existing ``<id>.jsonl`` of this
    session, else that file in one of the workspace folders of ``projects`` (``workbuddy_projects``), else None.

    The record is named by the session's store id when it has one (``record_id``, the hook's ``agent_id``), else by
    the session id.  The hook's path can be wrong (``.json`` for ``.jsonl``, cut two characters short), so
    any other path is not read and the record is looked for by its name instead."""
    names = [
        f"{name.strip()}.jsonl"
        for name in (record_id, session_id)
        if type(name) is str
        and name.strip()
        and not any(mark in name for mark in "/\\:")
        and name.strip() not in (".", "..")
    ]
    if type(value) is str and value.strip():
        path = Path(value)
        if path.is_absolute() and path.name in names and path.is_file():
            return path
    root = projects if projects is not None else workbuddy_projects()
    try:
        folders = sorted(folder for folder in root.iterdir() if folder.is_dir())
    except OSError:
        return None
    for name in names:
        for folder in folders:
            if (folder / name).is_file():
                return folder / name
    return None


def record_path(value: object, session_id: str) -> Path | None:
    """The session's own record: an absolute path to an existing ``<session id>.jsonl``, or None."""
    if type(value) is not str or not value.strip():
        return None
    path = Path(value)
    if not path.is_absolute() or path.name != f"{session_id}.jsonl" or not path.is_file():
        return None
    return path


def _workbuddy_file(payload: dict, session_id: str) -> Path | None:
    return workbuddy_record_path(payload.get("transcript_path"), session_id, record_id=payload.get("agent_id"))


#: The 16 MiB tail bounds per-prompt I/O while leaving room for records after the latest compaction; if a larger
#: session record has no compaction in that tail, ``context_since`` returns ``None`` instead of treating the whole
#: session record as in context. Antigravity uses a 2 MiB tail window so large transcripts stay bounded.
_CONTEXT_TAIL_BYTES = 16 * 1024 * 1024
_ANTIGRAVITY_CONTEXT_TAIL_BYTES = 2 * 1024 * 1024
#: What a record line naming a compaction holds: the summary that replaces what came before, or its boundary.  Only
#: the names: a line is parsed and its values checked (``_compaction``) whatever spacing its JSON has.
_COMPACTION_MARKS = (b'"isCompactSummary"', b'"compact_boundary"')


def _compaction(row: object) -> str | None:
    """The moment of a record line that is a compaction of the main session (not of a subagent's), or None."""
    if not isinstance(row, dict) or row.get("isSidechain"):
        return None
    boundary = row.get("type") == "system" and row.get("subtype") == "compact_boundary"
    if row.get("isCompactSummary") is True or boundary:
        return _stamp(row.get("timestamp"))
    return None


def _claude_opening(row: object) -> str | None:
    if isinstance(row, dict) and not row.get("isSidechain"):
        return _stamp(row.get("timestamp"))
    return None


def _antigravity_compaction(row: object) -> str | None:
    if (
        isinstance(row, dict)
        and type(row.get("step_index")) is int
        and (row.get("type"), row.get("source")) == ("CHECKPOINT", "SYSTEM")
    ):
        return _stamp(row.get("created_at"))
    return None


def _antigravity_opening(row: object) -> str | None:
    if isinstance(row, dict) and type(row.get("step_index")) is int:
        return _stamp(row.get("created_at"))
    return None


_MINIMAX_COMPACTION_MARKS = (*_COMPACTION_MARKS, b'"compactionSummary"')


def _minimax_compaction(row: object) -> str | None:
    moment = _compaction(row)
    if moment is not None:
        return moment
    if (
        isinstance(row, dict)
        and not row.get("isSidechain")
        and row.get("type") == "system"
        and row.get("subtype") == "compactionSummary"
    ):
        return _stamp(row.get("timestamp"))
    return None


def _minimax_opening(row: object) -> str | None:
    if not isinstance(row, dict) or row.get("isSidechain"):
        return None
    kind = row.get("type")
    if kind in {"user", "assistant"}:
        return _stamp(row.get("timestamp"))
    # System rows such as plugin_hook_context may omit sessionId; only use system rows that carry
    # an explicit sessionId or mark a compactionSummary checkpoint so sessionless rows cannot abort scans.
    if kind == "system" and (row.get("subtype") == "compactionSummary" or type(row.get("sessionId")) is str):
        return _stamp(row.get("timestamp"))
    return None


_COMPACTION_SPECS: dict[
    str, tuple[tuple[bytes, ...], Callable[[object], str | None], Callable[[object], str | None]]
] = {
    "claude-code": (_COMPACTION_MARKS, _compaction, _claude_opening),
    "antigravity": ((b'"CHECKPOINT"',), _antigravity_compaction, _antigravity_opening),
    # MiniMax Code rewrites .compatible.jsonl in place on compaction (often starting with a
    # system compactionSummary checkpoint row), so both explicit markers and opening rows work.
    "minimax-code": (_MINIMAX_COMPACTION_MARKS, _minimax_compaction, _minimax_opening),
}
CONTEXT_SINCE_FORMATS = frozenset(_COMPACTION_SPECS)


def _line(raw: bytes) -> object:
    try:
        return json.loads(raw.lstrip(b"\xef\xbb\xbf"))
    except (ValueError, RecursionError):
        return None


def _minimax_session_matches(
    row: object, session_id: str | None, *, allow_sessionless_compaction: bool = False
) -> bool:
    if session_id is None:
        return True
    if not isinstance(row, dict):
        return False
    sid = row.get("sessionId")
    if sid == session_id:
        return True
    return (
        allow_sessionless_compaction
        and sid is None
        and not row.get("isSidechain")
        and row.get("type") == "system"
        and row.get("subtype") == "compactionSummary"
    )


def _minimax_tail_session_ok(path: Path, lines: list[bytes], session_id: str) -> bool:
    """Confirm no foreign non-sidechain sessionId appears in the tail and ownership matches."""
    matched_row = False
    for raw in lines:
        if not raw.strip():
            continue
        parsed = _line(raw)
        if not isinstance(parsed, dict) or parsed.get("isSidechain"):
            continue
        sid = parsed.get("sessionId")
        if sid is not None:
            if sid != session_id:
                return False
            matched_row = True
    return matched_row or minimax_code_record_path(str(path), session_id) is not None


def context_since(path: Path, *, record_format: str = "claude-code", session_id: str | None = None) -> str | None:
    """Since when the asking host's model still holds the session's own turns word for word: the session record's last
    compaction, or its first line when it has had none.  None when that cannot be told: an unsupported format, a record
    that cannot be read, or one longer than the bounded tail window with no compaction in that much of its end.

    What was said before a compaction reaches the model only as the compaction's summary, so an automatic recall may
    bring it back; what was said after it is still there, and recalled it would be a second copy."""
    spec = _COMPACTION_SPECS.get(record_format)
    if spec is None:
        return None
    marks, compaction_of, opening_of = spec
    tail_limit = _ANTIGRAVITY_CONTEXT_TAIL_BYTES if record_format == "antigravity" else _CONTEXT_TAIL_BYTES
    tail_bytes = min(tail_limit, READ_BYTES)
    try:
        with path.open("rb") as handle:
            start = max(0, handle.seek(0, os.SEEK_END) - tail_bytes)
            handle.seek(start)
            lines = handle.read(tail_bytes).split(b"\n")
    except OSError:
        return None
    if start > 0:
        lines = lines[1:]  # cut by where the read began
    verify_session = session_id if record_format == "minimax-code" else None
    allow_sessionless = False
    if verify_session is not None:
        if not _minimax_tail_session_ok(path, lines, verify_session):
            return None
        allow_sessionless = True
    for raw in reversed(lines):
        if any(mark in raw for mark in marks):
            parsed = _line(raw)
            if (moment := compaction_of(parsed)) is not None:
                return (
                    moment
                    if _minimax_session_matches(parsed, verify_session, allow_sessionless_compaction=allow_sessionless)
                    else None
                )
    if start > 0:
        return None
    for raw in lines:
        parsed = _line(raw)
        if (moment := opening_of(parsed)) is not None:
            return (
                moment
                if _minimax_session_matches(parsed, verify_session, allow_sessionless_compaction=allow_sessionless)
                else None
            )
    return None


# File grammars stay here. The registry associates each host with its native format.
_FILE_FORMATS = {
    "claude-code": (said, lambda payload, session: record_path(payload.get("transcript_path"), session)),
    "workbuddy": (workbuddy_said, _workbuddy_file),
    "codex": (codex_said, lambda payload, session: codex_record_path(payload.get("transcript_path"), session)),
    "antigravity": (
        antigravity_said,
        lambda payload, session: antigravity_record_path(payload.get("transcript_path"), session),
    ),
    "minimax-code": (
        minimax_code_said,
        lambda payload, session: minimax_code_record_path(payload.get("transcript_path"), session),
    ),
}
PARSERS = {
    host: _FILE_FORMATS[profile.record_format][0]
    for host, profile in HOSTS.items()
    if profile.record_format in _FILE_FORMATS
}
_RECORD_PROFILES = {parser: HOSTS[host] for host, parser in PARSERS.items()}


def host_record_path(host: str, payload: dict, session_id: str) -> Path | None:
    """Resolve the host's own record identically for local and remote capture."""
    profile = HOSTS.get(host)
    format_ = _FILE_FORMATS.get(profile.record_format) if profile and profile.record_format else None
    if format_ is not None:
        return format_[1](payload, session_id)
    return record_path(payload.get("transcript_path"), session_id)


class RecordPage(list[tuple[int, Said | None]]):
    """A bounded page and the directory attested at each context-change offset.

    Directory checkpoints describe source provenance, never grants. Keeping context-only lines lets a later page
    continue an interrupted turn without treating the host home or the next turn's directory as the original one.
    """

    def __init__(self, offset: int, directory: str | None) -> None:
        super().__init__()
        self.directories: list[tuple[int, str | None]] = [(offset, directory)]

    def directory_at(self, offset: int) -> str | None:
        """Return the last attested directory at or before the acknowledged byte offset."""
        return next((value for end, value in reversed(self.directories) if end <= offset), None)

    def observe_directory(self, end: int, row: object, profile: HostProfile | None, *, visible: bool) -> None:
        """Interpret only the host-declared context records or visible message fields."""
        if profile is None or not isinstance(row, dict):
            return
        if profile.record_directory_events is not None:
            kind = row.get("type")
            if type(kind) is not str or kind not in profile.record_directory_events:
                return
        elif not visible:
            return
        value: object = row
        for key in profile.record_directory:
            if not isinstance(value, dict) or key not in value:
                return
            value = value[key]
        try:
            directory = normalize_project_path(value, require_identity=True) if type(value) is str else None
        except ContractError:
            directory = None
        self.directories.append((end, directory))


_MAX_JSONL_LINE_BYTES = 4 * 1024 * 1024


def _read_bounded_line(handle, max_bytes: int = _MAX_JSONL_LINE_BYTES) -> tuple[bytes | None, int, bool]:
    """Read one newline-terminated line bounded in memory; oversize lines drain to EOL and return None."""
    line = handle.readline(max_bytes + 1)
    if not line:
        return None, 0, False
    if len(line) <= max_bytes:
        return (line, len(line), True) if line.endswith(b"\n") else (None, 0, False)
    if line.endswith(b"\n"):
        return None, len(line), True
    consumed = len(line)
    while True:
        chunk = handle.readline(65536)
        if not chunk:
            return None, 0, False
        consumed += len(chunk)
        if chunk.endswith(b"\n"):
            return None, consumed, True


def read(
    path: Path,
    offset: int,
    *,
    limit: int = READ_BYTES,
    rows: Callable[[object], Said | None] = said,
    directory: str | None = None,
    session_id: str | None = None,
) -> RecordPage:
    """Read complete lines under a byte budget, carrying host-attested directory changes through the page.

    A final line without its newline is still being written. Its offset and context wait for the next read.
    """
    lines = RecordPage(offset, directory)
    profile = _RECORD_PROFILES.get(rows)
    with path.open("rb") as handle:
        handle.seek(offset)
        position = offset
        while position - offset < limit:
            line, consumed, complete = _read_bounded_line(handle)
            if not complete:
                break
            position += consumed
            if line is None:
                row = None
            else:
                try:
                    row = json.loads(line.lstrip(b"\xef\xbb\xbf"))
                except (ValueError, RecursionError):
                    row = None
            if (
                rows is workbuddy_said
                and session_id is not None
                and isinstance(row, dict)
                and row.get("type") == "message"
                and row.get("sessionId") != session_id
            ):
                raise ValueError("record_session_mismatch")
            if (
                rows is minimax_code_said
                and session_id is not None
                and isinstance(row, dict)
                and not row.get("isSidechain")
                and not row.get("isMeta")
                and not row.get("isCompactSummary")
                and row.get("type") in {"user", "assistant"}
                and row.get("sessionId") != session_id
            ):
                raise ValueError("record_session_mismatch")
            # Antigravity rewrites running steps in place. Acknowledge these
            # bytes only after the native client has finished the visible step.
            if rows is antigravity_said and isinstance(row, dict) and row.get("status") == "RUNNING":
                if _antigravity_role(row) is not None:
                    break
            entry = rows(row)
            lines.observe_directory(position, row, profile, visible=entry is not None)
            if entry is not None:
                entry = replace(entry, cwd=lines.directory_at(position))
                if rows is codex_said and entry.entry_id.startswith("rollout:"):
                    entry = replace(entry, entry_id=f"rollout:{position}")
            lines.append((position, entry))
    return lines


def _head(path: Path, length: int) -> str:
    with path.open("rb") as handle:
        return hashlib.sha256(handle.read(length)).hexdigest()


class Cursor:
    """Where the last read of one session's record stopped."""

    def __init__(self, home: Path, session_id: str, record: Path) -> None:
        name = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32]
        self.path = home / "scope-recall" / "transcripts" / f"{name}.json"
        self.record = record

    def load(self) -> int:
        """The saved offset, or 0 when there is none or the record is no longer the one it was taken on."""
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            if self.record.name in _AGY_RECORD_FILES and (
                not isinstance(saved, dict) or saved.get("agy_record") != self.record.name
            ):
                return 0  # Full and abridged logs can have identical prefixes but different offsets.
            offset, head = saved["offset"], saved["head"]
            if type(offset) is not int or not 0 <= offset <= self.record.stat().st_size:
                return 0
            return offset if head == _head(self.record, min(offset, _HEAD_BYTES)) else 0
        except (OSError, ValueError, KeyError, TypeError):
            return 0

    def directory(self) -> str | None:
        """Return cached provenance only while the saved byte offset still belongs to this record."""
        if self.load() <= 0:
            return None
        try:
            value = json.loads(self.path.read_text(encoding="utf-8")).get("directory")
            return value if type(value) is str and Path(value).is_absolute() else None
        except (OSError, ValueError, AttributeError):
            return None

    def save(self, offset: int, *, directory: str | None = None) -> None:
        """Keep ``offset`` for the next read; a cursor that cannot be written only costs a longer next read."""
        try:
            state = {"offset": offset, "head": _head(self.record, min(offset, _HEAD_BYTES)), "directory": directory}
            if self.record.name in _AGY_RECORD_FILES:
                state["agy_record"] = self.record.name
            atomic_write(self.path, json.dumps(state).encode("utf-8"))
        except OSError:
            pass

    def save_state(self, **fields: object) -> None:
        """Keep the capture inbox's logical outcome beside the disposable offset, without source content."""
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            saved.update(fields)
            atomic_write(self.path, json.dumps(saved).encode("utf-8"))
        except (OSError, ValueError):
            pass
