"""Keep one copy of each distinct body, and say how many were folded away.

The retrieval pipeline de-duplicates on ``(kind, ref, revision)``, which is
*identity*, not content.  A legacy import that re-delivers the same bodies
under fresh identities would let one document hold most of a packet's slots
and push the answer out entirely.  Collapsing copies prevents that.

Collapsing is not truncation.  The surviving copy carries the same body apart
from leading or trailing whitespace, so no content is lost and coverage is not
reduced; that is why this gap has its own prefix rather than reusing
``coverage_truncated``.  It is still recorded, because "six items from six
sources" and "six items from three" are different facts about the evidence.

A duplicate is *two different objects carrying the same body*.  Two revisions
of one object are not duplicates however identical their text: ``history`` and
``as_of`` exist precisely to show those side by side.  So a collision is
folded only when the colliding items have different refs.

Not responsible for: stopping duplicates at capture, or choosing which copy is
canonical.  The caller passes candidates in the order it wants them kept and
the first occurrence wins, so the ranking already made that decision.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable

#: Gap emitted when copies were folded away.  Deliberately *not* the
#: ``coverage_truncated`` vocabulary: nothing was cut, so coverage is intact.
DUPLICATE_GAP_PREFIX = "duplicates_collapsed"
_OAI_CITATION_OPEN = "<oai-mem-citation>"
_OAI_CITATION_CLOSE = "</oai-mem-citation>"
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
#: Envelope keys allowed on host checklist/todo tool payloads whose transient status flips repeat the same list.
_TODO_ENVELOPE_KEYS = frozenset(
    {"todos", "summary", "count", "completed", "pending", "in_progress", "status", "success", "message"}
)
#: Per-item keys permitted in a status-only host checklist entry.
_TODO_ITEM_KEYS = frozenset({"id", "content", "title", "status", "activeForm", "completed", "done"})


def strip_trailing_oai_citations(message: str) -> str:
    """Remove trailing block-level ``<oai-mem-citation>`` envelopes in O(N) without regex backtracking."""
    text = message
    while True:
        trimmed = text.rstrip(" \t\r\n")
        lower = trimmed.translate(_ASCII_LOWER)
        if not lower.endswith(_OAI_CITATION_CLOSE):
            return text
        close_pos = len(trimmed) - len(_OAI_CITATION_CLOSE)
        open_pos = lower.rfind(_OAI_CITATION_OPEN, 0, close_pos)
        if open_pos < 0 or _OAI_CITATION_CLOSE in lower[open_pos + len(_OAI_CITATION_OPEN) : close_pos]:
            return text
        if open_pos > 0 and trimmed[open_pos - 1] not in "\r\n":
            return text
        text = trimmed[:open_pos].rstrip(" \t\r\n")


def _todo_checklist_key(content: str) -> str | None:
    """Return a status-invariant digest when ``content`` is a host checklist tool snapshot, else ``None``."""
    stripped = content.lstrip()
    if not stripped.startswith("{") or '"todos"' not in stripped or len(stripped) > 65536:
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return None
    if type(parsed) is not dict or not parsed.keys() <= _TODO_ENVELOPE_KEYS:
        return None
    todos = parsed.get("todos")
    if type(todos) is not list or not todos:
        return None
    items: list[tuple[str, str]] = []
    for entry in todos:
        if type(entry) is not dict or not entry.keys() <= _TODO_ITEM_KEYS:
            return None
        label = entry.get("content") if isinstance(entry.get("content"), str) else entry.get("title")
        if not isinstance(label, str) or not label.strip():
            return None
        raw_id = entry.get("id")
        item_id = "" if raw_id is None else str(raw_id).strip()
        items.append((item_id, label.strip()))
    canonical = json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    return "todo_checklist:" + hashlib.sha256(canonical.encode("utf-8", "replace")).hexdigest()


def content_key(obj: Any) -> tuple[str, str]:
    """Identity of *what an item says*, independent of which row said it.

    Kind is part of the key so a claim is never folded into an event that
    happens to quote it verbatim -- they carry different authority.
    Leading/trailing whitespace is stripped so dual-captured copies differing
    only by a leading or trailing newline still fold together.  Host checklist
    tool observations carrying identical items across status transitions fold
    to their highest-ranked snapshot.
    """
    kind = getattr(obj, "kind", "") or ""
    content = getattr(obj, "content", "") or ""
    if type(content) is not str:
        content = str(content)
    if kind == "event" and getattr(obj, "origin", "") == "tool_observation":
        checklist_key = _todo_checklist_key(content)
        if checklist_key is not None:
            return str(kind), checklist_key
    normalized = content
    if kind == "event" and getattr(obj, "origin", "") == "assistant_visible" and _OAI_CITATION_OPEN in content.lower():
        normalized = strip_trailing_oai_citations(content)
    body = hashlib.sha256(normalized.strip().encode("utf-8", "replace")).hexdigest()
    return str(kind), body


def duplicate_gap(collapsed: int) -> str | None:
    """One gap naming how many copies were folded, or ``None`` for none."""
    if type(collapsed) is not int or type(collapsed) is bool or collapsed <= 0:
        return None
    return f"{DUPLICATE_GAP_PREFIX}:{collapsed}"


def note_duplicates(gaps: list[str] | None, collapsed: int) -> None:
    """Append the collapse gap when there was one.  Accepts ``None`` for
    callers with no gap list, so a read path never branches around this."""
    if gaps is None:
        return
    gap = duplicate_gap(collapsed)
    if gap is not None and gap not in gaps:
        gaps.append(gap)


def parse_duplicate_gap(gap: Any) -> int | None:
    """Read a collapse gap back into its count, or ``None`` if it is not one."""
    if type(gap) is not str or not gap.startswith(DUPLICATE_GAP_PREFIX + ":"):
        return None
    try:
        return int(gap.split(":", 1)[1])
    except (ValueError, TypeError):
        return None


class DistinctContent:
    """Admits the first copy of each body and counts the rest.

    Stateful because a packet is assembled in two passes -- query evidence
    first, then background -- and a background item that merely repeats the
    evidence wastes a slot exactly as any other duplicate does.  One instance
    spans both passes, so the packet as a whole never says the same thing
    twice.
    """

    __slots__ = ("_spoken_by", "collapsed")

    def __init__(self) -> None:
        # content key -> ref of the object that first said it
        self._spoken_by: dict[tuple[str, str], str] = {}
        self.collapsed = 0

    def admits(self, obj: Any) -> bool:
        """True for a body not yet said, or for another revision of the object
        that already said it; False only for a copy from a different object."""
        key = content_key(obj)
        ref = getattr(obj, "ref", "") or ""
        ref = ref if type(ref) is str else str(ref)
        spoken_by = self._spoken_by.get(key)
        if spoken_by is None:
            self._spoken_by[key] = ref
            return True
        if ref and spoken_by == ref:
            return True
        self.collapsed += 1
        return False

    def filtered(self, pairs: Iterable[tuple[Any, Any]]) -> list[tuple[Any, Any]]:
        """Keep ``(candidate, object)`` pairs whose object is a first copy."""
        return [pair for pair in pairs if self.admits(pair[1])]


__all__ = [
    "DUPLICATE_GAP_PREFIX",
    "DistinctContent",
    "content_key",
    "duplicate_gap",
    "note_duplicates",
    "parse_duplicate_gap",
]
