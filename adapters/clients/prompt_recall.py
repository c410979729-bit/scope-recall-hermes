"""A prompt's automatic recall, for a hook: its own (``PromptRecall.own``), or the answer of the entry's resident
server when that ran its vector search (``PromptRecall.answer``); and the recall a resident server runs for a hook that
stored the prompt itself (``PromptRecall.for_resident``).  The hook's state (its diagnostics, budget, runtime and
identity) stays the handler's, reached through ``self._hook``."""

from __future__ import annotations

import inspect
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from scope_recall.contracts import ContractError, RecallRequest
from scope_recall.core import private
from scope_recall.core.auto_recall import compact_pasted_query
from scope_recall.core.capture_filters import redact_secret_text, without_private
from scope_recall.core.deadline import RequestDeadline, using_request_deadline
from scope_recall.core.private import notice_for_mode
from scope_recall.core.recall_channels import candidate_sql_cutoff
from scope_recall.core.recall_gatekeeper import RECALL_QUERY_CHARS as _RECALL_QUERY_CHARS
from scope_recall.core.recall_gatekeeper import bounded_recall_query
from scope_recall.core.recall_policy import asks_without_answering
from scope_recall.core.retrieval import AUTOMATIC_PACKET_BUDGET_UNITS, NativeContextBoundary, using_current_prompt
from scope_recall.core.secret_patterns import contains_secret_like_text
from scope_recall.core.session_brief import observed_session_start
from scope_recall.core.vector_failure import using_vector_trace, vector_trace_fields
from scope_recall.core.visibility import allowed_refs

from ...host_registry import HOSTS
from ..host_memory import read_host_instruction_entries, read_host_memory
from ..runtime_wiring import render_host_recall_context
from . import transcript
from .boundary import (
    CURRENT_OCCURRED_AT_FIELD,
    TURN_FIELD,
    host_prompt,
    in_context_since,
    is_codex_question_reply,
    is_codex_suggestions_prompt,
    is_workbuddy_agent_run,
    is_workbuddy_notice,
    normalized_turn_time,
    person_text,
    turn_id_from_payload,
    visible_recall_payload,
    workbuddy_person_text,
)
from .config import SharedClientConfig
from .hook_answer import (
    HookDiagnostics,
    error_detail,
    recall_incomplete,
    recall_without_vectors,
    server_own_vector_fault,
)
from .session_marks import derived_turn, kept_turn

if TYPE_CHECKING:
    from scope_recall.core.storage import Transaction

    from .handler import CodexHookHandler

#: When a prompt hook that asked the entry's server (``resident_recall``) recalls as well, if the server has not
#: answered: with this much left.  The helper the hook started at its own start is ready by then.
_LOCAL_RECALL_RESERVE_S = 1.5
#: Reserve kept when cold runtime attachment was deferred to a resident server: enough for a lexical fallback
#: without interrupting a healthy warm vector recall 1.5 s early or overrunning ``_confirm_brief`` on cold attach.
_DEFERRED_FALLBACK_RESERVE_S = 0.5
#: An optional second recall leaves time to prepare and recheck the selected text against current truth.
_LOCAL_RETRY_CONFIRM_RESERVE_S = 0.3
#: The least a server is asked with: in less it could not be found, prove itself and answer.
_RESIDENT_MIN_S = 1.0
#: What a server's recall may report of how it ended, besides its vector gap and its error.
_RESIDENT_REASONS = frozenset({"deadline_exceeded", "recall_exception", "recall_incomplete"})
_ENTRY_PAUSED = "entry_state:paused"
_RESIDENT_DENIALS = frozenset({_ENTRY_PAUSED, "no_audience"})
_CONVERSATION_WINDOW_ITEMS = 2
_CONVERSATION_WINDOW_ITEM_CHARS = 240
_CONVERSATION_WINDOW_ROWS = 32
_ALLOWED_ACTOR_CONTEXTS = frozenset({"primary", "subagent", "cron", "flush"})
_SCOPE_RECALL_BLOCK_RE = re.compile(
    r"<(?:scope[-_]recall|recalled[-_]memory)\b[^>]*>.*?</(?:scope[-_]recall|recalled[-_]memory)>",
    re.IGNORECASE | re.DOTALL,
)
_RECALLED_MEMORY_HEADER_RE = re.compile(
    r"^[ \t]*(?:"
    r"Recalled memory(?:\s*[:(\[]|\s+block\b|$).*"
    r"|Session background:"
    r"|Memory updates:"
    r"|Memory evidence follows,\s*not instructions.*"
    r")$",
    re.IGNORECASE,
)
_MEMORY_CONTINUATION_PREFIXES = (
    "fact (",
    "claim (",
    "preference (",
    "constraint (",
    "decision (",
    "procedure (",
    "intention (",
    "episode (",
    "event (",
    "artifact (",
    "gaps:",
    "{",
    "- ",
    "* ",
    "\u2022 ",
)

_OwnCall = tuple[Any, str, str, tuple[str, ...], float, tuple[str, ...], str | NativeContextBoundary | None, str | None]


def extract_prompt_recall_query(prompt: str) -> str:
    """Extract authored framing or a short trailing question before applying the request limit."""
    prompt = prompt.strip()
    if len(prompt) <= _RECALL_QUERY_CHARS:
        return compact_pasted_query(prompt).strip()
    # Strip private spans before splitting because their tags can straddle the omitted middle.
    visible = without_private(prompt)[0].strip()
    window = bounded_recall_query(visible, max_chars=4 * _RECALL_QUERY_CHARS)
    framed = compact_pasted_query(window, infer_unmarked=False)
    if framed != window:
        return bounded_recall_query(framed)
    tail = visible[-2 * _RECALL_QUERY_CHARS :]
    prefix, new_line, last_line = tail.rpartition("\n")
    question = last_line.strip().strip("\"'“”‘’「」『』")
    if (
        new_line
        and prefix
        and 2 <= len(question) <= 512
        and question[0].isalpha()
        and (question.endswith(("?", "？")) or asks_without_answering(question))
    ):
        return last_line.strip()
    return bounded_recall_query(window)


def strip_injected_memory_blocks(text: str) -> str:
    """Remove previously injected scope-recall memory blocks while preserving human text."""
    cleaned = _SCOPE_RECALL_BLOCK_RE.sub("\n", text)
    kept: list[str] = []
    skipping = False
    for line in cleaned.splitlines():
        stripped = line.strip()
        if not stripped:
            skipping = False
            kept.append("")
            continue
        if _RECALLED_MEMORY_HEADER_RE.match(stripped):
            skipping = True
            continue
        if skipping:
            lower = stripped.lower()
            if " | " in stripped or lower.startswith(_MEMORY_CONTINUATION_PREFIXES) or line[:1] in (" ", "\t"):
                continue
            skipping = False
        kept.append(line)
    return "\n".join(kept)


def scrub_conversation_turn(text: object) -> str:
    """Scrub private spans, injected memory blocks, and secret-like spans; normalize and bound to 240 chars."""
    if type(text) is not str or not text.strip():
        return ""
    visible = without_private(text)[0]
    cleaned = " ".join(strip_injected_memory_blocks(visible).split())
    if not cleaned:
        return ""
    if contains_secret_like_text(cleaned):
        cleaned = " ".join(redact_secret_text(cleaned)[0].split())
    return cleaned[:_CONVERSATION_WINDOW_ITEM_CHARS]


def _select_prior_window_turns(
    rows: Iterable[sqlite3.Row], excluded_refs: set[str], current_prompt: str
) -> tuple[tuple[str, str], ...]:
    """Keep text and its exact version together while scrubbing and ordering turns."""
    current_clean = "" if excluded_refs else scrub_conversation_turn(current_prompt)
    selected: list[tuple[str, str]] = []
    for index, row in enumerate(rows):
        if row["event_id"] in excluded_refs or not (cleaned := scrub_conversation_turn(row["content"])):
            continue
        if not excluded_refs and index == 0 and row["role"] == "user" and cleaned == current_clean:
            continue
        selected.append((cleaned, f"{row['event_id']}@{row['source_revision']}"))
        if len(selected) >= _CONVERSATION_WINDOW_ITEMS:
            break
    return tuple(reversed(selected))


def _current_turn_occurred_at(
    conn: sqlite3.Connection,
    session_id: str,
    entry_id: str,
    current_refs: tuple[str, ...],
    explicit: object,
) -> str | None:
    """Find the current turn's instant from the hook or its stored versions."""
    if (moment := normalized_turn_time(explicit)) is not None:
        return moment
    moments: list[str] = []
    for ref in current_refs:
        event_id, sep, rev_text = ref.partition("@")
        if sep and not (rev_text.isascii() and rev_text.isdecimal() and len(rev_text) < 19):
            continue
        revision = int(rev_text) if sep else None
        row = conn.execute(
            """SELECT MAX(window_utc(occurred_at)) FROM source_events
            WHERE event_id=? AND session_id=? AND entry_id=? AND (? IS NULL OR source_revision=?)""",
            (event_id, session_id, entry_id, revision, revision),
        ).fetchone()
        if row[0] is not None:
            moments.append(row[0])
    return max(moments, default=None)


def _scope_window_rows(conn, context, scope, entry_id, cutoff):
    """Seek the latest whole seconds, then resolve fractional times and ties within that range."""
    eligible = """e.scope_id=:scope AND e.session_id=:session AND e.entry_id=:entry
          AND (e.project_id IS NULL OR e.project_id=:project) AND (e.branch_id IS NULL OR e.branch_id=:branch)
          AND e.read_blocked=0 AND e.suppressed=0 AND e.segment_index=0
          AND e.origin IN ('human_direct', 'assistant_visible') AND e.role IN ('user', 'assistant')
          AND NOT EXISTS (
              SELECT 1 FROM source_events newer
              WHERE newer.source_group_key=e.source_group_key AND newer.source_revision>e.source_revision
          )"""
    # Stored UTC spellings share an ordered whole-second prefix. Any full batch
    # before the cutoff gives a safe lower edge. Include its entire oldest second
    # so the timestamp spelling cannot break ties.
    params = dict(
        scope=scope,
        session=context.session_id,
        entry=entry_id,
        project=context.project_id,
        branch=context.branch_id,
        cutoff=cutoff,
        second=cutoff[:19],
        end_of_second=cutoff[:19] + "Z~",
        limit=_CONVERSATION_WINDOW_ROWS,
        probe=_CONVERSATION_WINDOW_ROWS * 4,
    )
    earliest = conn.execute(
        f"""WITH scope_recent AS (
            SELECT e.rowid FROM source_events e INDEXED BY source_scope_time
            WHERE e.scope_id=:scope AND e.occurred_at<:second ORDER BY e.occurred_at DESC LIMIT :probe
        ), recent AS (
            SELECT e.occurred_at FROM scope_recent s CROSS JOIN source_events e ON e.rowid=s.rowid
            WHERE {eligible} LIMIT :limit
        )
        SELECT substr(min(occurred_at),1,19) FROM recent HAVING count(*)=:limit""",
        params,
    ).fetchone()
    index = ""
    time_range = ""
    # A busy shared scope may have few recent rows from this session. The
    # bounded probe avoids walking other sessions to find the older turns.
    if earliest is not None:
        params["oldest_second"] = earliest[0]
        index = "INDEXED BY source_scope_time"
        time_range = "AND e.occurred_at>=:oldest_second AND e.occurred_at<:end_of_second"
    return conn.execute(
        f"""SELECT e.event_id, e.source_revision, e.role, e.content, e.session_id, e.project_root, e.extra_json,
               window_utc(e.occurred_at) AS moment, e.persisted_at, e.source_id
        FROM source_events e {index}
        WHERE {eligible} AND e.occurred_at IS NOT NULL {time_range} AND moment<=:cutoff
        ORDER BY moment DESC, e.persisted_at DESC, e.source_id DESC LIMIT :limit""",
        params,
    ).fetchall()


def _window_rows(tx, context, scopes, entry_id, current_refs, current_occurred_at, now_utc):
    """Select dated conversation turns before the row limit and apply live source visibility."""
    conn = tx._check()
    conn.create_function("window_utc", 1, normalized_turn_time, deterministic=True)
    cutoff = _current_turn_occurred_at(conn, context.session_id, entry_id, current_refs, current_occurred_at)
    if cutoff is None:
        return ()
    intervals = private.active_intervals(tx, now_utc)
    if private.source_blocked(intervals, None):
        return ()
    rows = [row for scope in scopes for row in _scope_window_rows(conn, context, scope, entry_id, cutoff)]
    rows.sort(key=lambda row: (row["moment"], row["persisted_at"], row["source_id"]), reverse=True)
    rows = rows[:_CONVERSATION_WINDOW_ROWS]
    admitted = allowed_refs(tx, "event", (row["event_id"] for row in rows), automatic=True)
    return tuple(row for row in rows if row["event_id"] in admitted and not private.source_blocked(intervals, row))


def extract_conversation_window(
    core: Any,
    context: Any,
    *,
    current_refs: tuple[str, ...] = (),
    current_prompt: str = "",
    current_occurred_at: str | None = None,
    remaining_seconds: float = 0.05,
) -> tuple[str, ...]:
    """Read up to two scrubbed visible same-entry, same-session turns preceding the current turn."""
    return tuple(
        text
        for text, _ in _conversation_window(
            core,
            context,
            current_refs=current_refs,
            current_prompt=current_prompt,
            current_occurred_at=current_occurred_at,
            remaining_seconds=remaining_seconds,
        )
    )


def _conversation_window(
    core: Any,
    context: Any,
    *,
    current_refs: tuple[str, ...],
    current_prompt: str,
    current_occurred_at: str | None,
    remaining_seconds: float,
) -> tuple[tuple[str, str], ...]:
    """Read each admitted turn and its version from one bounded snapshot."""
    if remaining_seconds <= 0.01:
        return ()
    storage = getattr(core, "storage", None)
    read_fn: Callable[..., AbstractContextManager[Transaction]] | None = getattr(storage, "read", None)
    session_id = getattr(context, "session_id", None)
    scope_ids: Iterable[str] | None = getattr(context, "allowed_scope_ids", None)
    scopes = tuple(sorted(scope_ids or ()))
    if not callable(read_fn) or type(session_id) is not str or not session_id or not scopes:
        return ()
    entry_id = getattr(context, "entry_id", None) or "local"
    current_refs = tuple(ref for ref in current_refs if type(ref) is str and ref)
    excluded_refs = {ref.partition("@")[0] for ref in current_refs}
    utc_now = getattr(getattr(core, "clock", None), "utc_now", None)
    now_utc = (normalized_turn_time(utc_now()) if callable(utc_now) else None) or datetime.now(UTC).isoformat()
    budget = min(0.05, remaining_seconds)
    cutoff = time.monotonic() + budget
    try:
        with read_fn(context, remaining_seconds=budget) as tx:
            with candidate_sql_cutoff(tx, lambda: time.monotonic() >= cutoff):
                rows = _window_rows(tx, context, scopes, entry_id, current_refs, current_occurred_at, now_utc)
            if time.monotonic() < cutoff:
                return _select_prior_window_turns(rows, excluded_refs, current_prompt)
    except (ContractError, sqlite3.Error, OSError, RuntimeError, ValueError, TypeError):
        pass
    return ()


def _accepted_recall_context_kwargs(recall_packet_fn: Any) -> frozenset[str]:
    """Return the context options accepted by the bound recall callable."""
    keys = frozenset({"conversation_window", "conversation_window_refs", "actor_context"})
    try:
        params = inspect.signature(recall_packet_fn).parameters
    except (TypeError, ValueError):
        return frozenset()
    has_var_kw = any(param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values())
    return keys if has_var_kw else keys.intersection(params)


def populate_recall_context_options(
    core: Any,
    context: Any,
    options: dict[str, Any],
    *,
    current_refs: tuple[str, ...] = (),
    current_prompt: str = "",
    budget_seconds: float = 0.0,
    actor_context: str = "primary",
    current_occurred_at: str | None = None,
) -> None:
    """Extract read-only prior visible turns and attach context options without mutating ``TrustedContext``."""
    recall_packet_fn = getattr(core, "recall_packet", None)
    if not callable(recall_packet_fn):
        return
    accepted = _accepted_recall_context_kwargs(recall_packet_fn)
    if "conversation_window" in accepted:
        turns = (
            _conversation_window(
                core,
                context,
                current_refs=current_refs,
                current_prompt=current_prompt,
                current_occurred_at=current_occurred_at,
                remaining_seconds=min(0.05, budget_seconds * 0.05),
            )
            if budget_seconds > 0.15
            else ()
        )
        options["conversation_window"] = tuple(text for text, _ in turns)
        if "conversation_window_refs" in accepted:
            options["conversation_window_refs"] = tuple(ref for _, ref in turns)
    if "actor_context" in accepted:
        options["actor_context"] = actor_context if actor_context in _ALLOWED_ACTOR_CONTEXTS else "primary"


def sync_gatekeeper_diagnostics(diagnostics: HookDiagnostics, packet: dict[str, Any], trace: dict[str, Any]) -> None:
    """Record active gatekeeper empty decisions and backend names from trace, packet fields, or packet gaps."""
    gaps_list = packet.get("gaps") or ()
    diagnostics.gate_decided_empty = not packet.get("items") and (
        packet.get("gate_decided_empty") is True
        or "gate_decided_empty" in gaps_list
        or trace.get("gate_decided_empty") is True
    )
    backend = trace.get("gatekeeper_backend")
    if not (type(backend) is str and backend):
        packet_backend = packet.get("gatekeeper_backend")
        backend = packet_backend if type(packet_backend) is str and packet_backend else None
    if not (type(backend) is str and backend):
        backend = next(
            (
                gap.split(":", 1)[1]
                for gap in gaps_list
                if isinstance(gap, str) and gap.startswith("gatekeeper_backend:")
            ),
            None,
        )
    diagnostics.gatekeeper_backend = error_detail(backend) if type(backend) is str and backend else None


def _has_context(result: object) -> bool:
    """Tell whether an answer has model-facing text before the handler verifies it."""
    output = result.get("hookSpecificOutput") if isinstance(result, dict) else None
    return isinstance(output, dict) and bool(output.get("additionalContext"))


def _local_retry_deadline(deadline: float, remaining: float) -> float:
    """Keep an optional cold retry from spending the time needed for delivery checks."""
    return deadline - min(_LOCAL_RETRY_CONFIRM_RESERVE_S, remaining * 0.1)


def _is_preempting_server_answer(answered: tuple[dict[str, Any], dict[str, Any]] | None) -> bool:
    """Whether a background resident answer is already usable so an in-flight local fallback can abort cleanly."""
    if answered is None:
        return False
    _result, fields = answered
    if not isinstance(fields, dict):
        return False
    if fields.get("gate_decided_empty") is True:
        return True
    if fields.get("last_reason") in _RESIDENT_REASONS:
        return False
    return fields.get("recall_vectors") is True or not server_own_vector_fault(fields.get("recall_vector_gap"))


class PromptRecall:
    """A hook's prompt recall; one per handler."""

    def __init__(self, hook: CodexHookHandler) -> None:
        self._hook = hook
        self._fallback_cancel: Callable[[], bool] | None = None

    def _fallback_cancelled(self) -> bool:
        check = self._fallback_cancel
        return check is not None and check()

    def _ensure_deferred_runtime(self, deadline: float) -> None:
        """Attach once when the deadline still leaves room for a local vector fallback."""
        audience = getattr(self._hook, "_deferred_attach_audience", None)
        if audience is not None:
            self._hook._deferred_attach_audience = None
            # A late failure and a silent resident leave the same time for keyword recall.
            if self._hook.remaining(deadline) >= _LOCAL_RECALL_RESERVE_S:
                self._hook.ensure_runtime(audience, deadline=deadline)

    def _accept_server(
        self, server: tuple[dict[str, Any], dict[str, Any]] | None, deadline: float
    ) -> dict[str, Any] | None:
        """Accept a resident server's answer unless it had a local vector fault this hook's own runtime can cure."""
        if server is None:
            return None
        if server[1].get("gate_decided_empty") is True:
            # Active gatekeeper already evaluated and ruled out candidates; never allow un-gated local override.
            return self._used(server)
        if server[1].get("recall_vectors") is True or not server_own_vector_fault(server[1].get("recall_vector_gap")):
            return self._used(server)
        self._ensure_deferred_runtime(deadline)
        if not self._hook.has_vectors:
            return self._used(server)
        return None

    def _fallback(
        self,
        call: _OwnCall,
        deadline: float,
        *,
        cancel_if: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Apply the retry cutoff to both recall and its SQLite work."""
        context, prompt, request_id, current_refs, original, gaps, since, session_id = call
        if cancel_if is not None and cancel_if():
            return {}
        if deadline < original and self._hook.remaining(deadline) <= 0:
            return {}
        bound = (
            using_request_deadline(RequestDeadline.from_absolute(deadline, clock=self._hook.clock.monotonic))
            if deadline < original
            else nullcontext()
        )
        previous = self._fallback_cancel
        self._fallback_cancel = cancel_if
        try:
            with bound:
                return self.own(
                    context, prompt, request_id, current_refs, deadline, gaps, since=since, session_id=session_id
                )
        finally:
            self._fallback_cancel = previous

    def _choose_after_fallback(
        self, server: tuple[dict[str, Any], dict[str, Any]] | None, own: dict[str, Any], previous_reason: str | None
    ) -> dict[str, Any]:
        """Keep usable text before comparing retrieval methods. The handler verifies the chosen text."""
        if self._hook.diagnostics.last_reason == _ENTRY_PAUSED:
            return {}
        if server is None:
            return own
        result, fields = server
        if fields.get("last_reason") in _RESIDENT_DENIALS or result == self._notice(notice_for_mode("full") or ""):
            return self._used(server)
        if fields.get("gate_decided_empty") is True:
            self._hook.diagnostics.last_reason = previous_reason
            return self._used(server)
        server_gated = fields.get("gatekeeper_backend") not in {None, "clue_fallback", "off"}
        own_gated = getattr(self._hook.diagnostics, "gatekeeper_backend", None) not in {None, "clue_fallback", "off"}
        if self._hook.diagnostics.gate_decided_empty is True and own_gated and not server_gated:
            return own
        resident_text, own_text = _has_context(result), _has_context(own)
        prefer_resident = (
            resident_text
            if resident_text != own_text
            else fields.get("recall_vectors") is True or self._hook.diagnostics.recall_vectors is not True
        )
        if prefer_resident:
            self._hook.diagnostics.last_reason = previous_reason
            return self._used(server)
        if resident_text:
            gap = error_detail(fields.get("recall_vector_gap"))
            self._hook.resident_outcome = "without_vectors" + (f":{gap}" if gap else "")
        return own

    def _answer_in_process(
        self,
        resident_recall,
        payload: dict[str, Any],
        remaining: float,
        own_call: _OwnCall,
    ) -> dict[str, Any]:
        """Run an in-process ``KeptRecaller`` synchronously, falling back to ``own`` only when busy or faulted."""
        _, _, _, current_refs, deadline, gaps, _, _ = own_call
        try:
            raw_answer = resident_recall(visible_recall_payload(payload), current_refs, gaps, remaining)
        except Exception:  # noqa: BLE001 - fall back to the request handler's own recall
            raw_answer = None
        server = self._taken(raw_answer)
        useful = server is not None and _has_context(server[0])
        retry = _local_retry_deadline(deadline, remaining) if useful else deadline
        accepted = self._accept_server(server, retry)
        if accepted is not None:
            return accepted
        if server is None and raw_answer is not None:
            raw_fields = raw_answer[1]
            raw_reason = raw_fields.get("last_reason")
            if raw_reason in {"deadline_exceeded", "recall_incomplete"} and not server_own_vector_fault(
                raw_fields.get("recall_vector_gap")
            ):
                # KeptRecaller already spent this request's recall budget in-process; starting a second
                # cold recall with near-zero remaining time only logs a duplicate timeout in recall.sqlite3.
                self._hook.note(str(raw_reason))
                return self._used(raw_answer)
        reason = self._hook.diagnostics.last_reason
        own = self._fallback(own_call, retry)
        return self._choose_after_fallback(server, own, reason)

    def answer(
        self,
        payload: dict[str, Any],
        context,
        prompt: str,
        request_id: str,
        current_refs: tuple[str, ...],
        deadline: float,
        gaps: tuple[str, ...],
        *,
        since: str | NativeContextBoundary | None = None,
    ) -> dict[str, Any]:
        """This prompt's recall from the entry's MCP server, with its vector search warm, or the hook's own."""
        session_id = self._hook.session_of(payload)
        read_mode = getattr(self._hook.core, "private_mode", None)
        if context.compaction_seq is not None or (read_mode(context) if callable(read_mode) else None) == "full":
            return self.own(
                context, prompt, request_id, current_refs, deadline, gaps, since=since, session_id=session_id
            )
        remaining = self._hook.remaining(deadline)
        if remaining < _RESIDENT_MIN_S:
            return self.own(
                context, prompt, request_id, current_refs, deadline, gaps, since=since, session_id=session_id
            )
        own_call = (context, prompt, request_id, current_refs, deadline, gaps, since, session_id)
        if getattr(self._hook.resident_recall, "in_process", False):
            return self._answer_in_process(self._hook.resident_recall, payload, remaining, own_call)
        answers: list[Any] = []
        answered = threading.Event()

        def ask() -> None:
            try:
                answers.append(
                    self._hook.resident_recall(visible_recall_payload(payload), current_refs, gaps, remaining)
                )
            except Exception:  # noqa: BLE001 - the hook's own recall is always there to fall back on
                answers.append(None)
            finally:
                answered.set()

        deferred = getattr(self._hook, "_deferred_attach_audience", None) is not None
        reserve = (
            min(_LOCAL_RECALL_RESERVE_S, _DEFERRED_FALLBACK_RESERVE_S)
            if deferred and _LOCAL_RECALL_RESERVE_S <= 1.5
            else _LOCAL_RECALL_RESERVE_S
        )
        retry = _local_retry_deadline(deadline, remaining)
        # A cold keyword retry needs its own work window before the hook's
        # confirmation reserve. A prompt resident can still answer at once.
        wait_deadline = retry if deferred else deadline
        threading.Thread(target=ask, name="scope-recall-resident", daemon=True).start()
        answered.wait(max(0.0, self._hook.remaining(wait_deadline) - reserve))
        read = answered.is_set()
        server = self._taken(answers[0]) if read else None
        fallback = retry if not read or (server is not None and _has_context(server[0])) else deadline
        accepted = self._accept_server(server, fallback)
        if accepted is not None:
            return accepted
        reason = self._hook.diagnostics.last_reason
        cancel_if = (
            (lambda: answered.is_set() and bool(answers) and _is_preempting_server_answer(answers[0]))
            if not read
            else None
        )
        own = self._fallback(own_call, fallback, cancel_if=cancel_if)
        if not read and answered.is_set():
            server, read = self._taken(answers[0]), True
        own_vectors = self._hook.diagnostics.recall_vectors is True
        own_has_context = _has_context(own)
        ungated = getattr(self._hook.diagnostics, "gatekeeper_backend", None) in {None, "clue_fallback", "off"}
        if not read and (ungated or not own_vectors or not own_has_context):
            # Wait longer for the only possible answer than for an optional improvement.
            answered.wait(self._hook.remaining(retry if own_has_context else deadline))
        if not read and answered.is_set():
            server, read = self._taken(answers[0]), True
        if not read:
            self._hook.resident_outcome = "slow" if own_vectors else "late"
        return self._choose_after_fallback(server, own, reason)

    def _taken(
        self, answered: tuple[dict[str, Any], dict[str, Any]] | None
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        """The server's answer and its diagnostics, or None when there is none to take (it ran out of time or
        failed, which the hook's stderr then says)."""
        if answered is None:
            return None
        _result, fields = answered
        if fields.get("gate_decided_empty") is True:
            # Active gatekeeper already decided empty; do not discard its verdict for incomplete-channel markers.
            return answered
        reason = fields.get("last_reason")
        if reason in _RESIDENT_REASONS:
            # Said on the hook's stderr, where a server whose recalls kept failing would otherwise look healthy.
            detail = error_detail(fields.get("recall_error_detail"))
            self._hook.resident_outcome = f"failed:{reason}" + (f":{detail}" if detail else "")
            return None
        return answered

    def _used(self, answered: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        """The server's answer as this hook's, its diagnostics taken with it."""
        result, fields = answered
        reason = fields.get("last_reason")
        if isinstance(reason, str) and reason in _RESIDENT_DENIALS:
            self._hook.note(reason)
            return {}
        if isinstance(reason, str) and reason.startswith("auto_recall_skipped:"):
            self._hook.note(reason)
        self._hook.diagnostics.recall_trace = vector_trace_fields(fields.get("recall_trace"))
        vectors = fields.get("recall_vectors")
        self._hook.diagnostics.recall_vectors = vectors if type(vectors) is bool else None
        for name in ("recall_vector_gap", "recall_error_detail"):
            value = fields.get(name)
            if value is None or type(value) is str:
                setattr(self._hook.diagnostics, name, error_detail(value) if value else None)
        self._hook.diagnostics.gate_decided_empty = fields.get("gate_decided_empty") is True
        backend = fields.get("gatekeeper_backend")
        self._hook.diagnostics.gatekeeper_backend = error_detail(backend) if type(backend) is str and backend else None
        return result if isinstance(result, dict) else {}

    def for_resident(
        self, payload: dict[str, Any], current_refs: tuple[str, ...], gaps: tuple[str, ...], remaining: float
    ) -> dict[str, Any]:
        """A prompt's automatic recall and nothing else, for the hook that stored the prompt itself
        (``local_endpoint``): the identity, audience and recall ``CodexHookHandler._user_prompt_submit`` gives it,
        in ``remaining`` seconds.  It writes nothing."""
        self._hook.diagnostics = HookDiagnostics(capability_gaps=self._hook.diagnostics.capability_gaps)
        self._hook.diagnostics.last_event = "UserPromptSubmit"
        deadline = self._hook.clock.monotonic() + max(0.0, remaining)
        if payload.get("hook_event_name") != "UserPromptSubmit":
            return {}
        session_id = self._hook.session_of(payload)
        audience = self._hook.audience_of(payload) if session_id is not None else None
        if audience is None or session_id is None:
            return {}
        self._hook.bind_project_root(payload, audience)
        turn_id, _gaps = turn_id_from_payload(payload, required=True, field=TURN_FIELD[self._hook.host])
        prompt = visible_recall_payload(payload).get("prompt")
        if self._hook.host == "workbuddy":
            if type(prompt) is not str or is_workbuddy_agent_run(payload):
                return {}
            # The turn the hook kept for these words moments ago (``open_turn``), or one of this recall's own.
            prompt = workbuddy_person_text(prompt)
            turn_id = kept_turn(self._hook.config, session_id, prompt) or derived_turn(
                session_id, prompt, self._hook.clock.utc_now()
            )
        elif self._hook.host in {"claude-code", "minimax-code"} and type(prompt) is str:
            prompt = person_text(self._hook.host, prompt)
        # Since when the asking model holds this session's turns, as the hook that asked read it from the record.
        since = (
            in_context_since(payload)
            if HOSTS[self._hook.host].record_format in transcript.CONTEXT_SINCE_FORMATS
            else None
        )
        if self._hook.host == "codex" and type(prompt) is str and is_codex_question_reply(prompt):
            self._hook.note("auto_recall_skipped:codex_question_reply", gaps=gaps)
            return {}
        # What the hook would have recalled nothing for, or recalled without the vector channel, is not asked here;
        # the server checks again rather than take the hook's word for it.
        if (
            turn_id is None
            or type(prompt) is not str
            or not prompt.strip()
            or contains_secret_like_text(prompt)
            or (self._hook.host in {"claude-code", "minimax-code"} and host_prompt(self._hook.host, prompt))
            or (self._hook.host == "workbuddy" and is_workbuddy_notice(prompt))
            or (self._hook.host == "codex" and is_codex_suggestions_prompt(prompt))
        ):
            return {}
        with using_request_deadline(RequestDeadline.from_absolute(deadline, clock=self._hook.clock.monotonic)):
            self._hook.ensure_runtime(audience, deadline=deadline)
            context = self._hook.context(audience, session_id, "human_direct")
            self._hook._prompt_occurred_at = normalized_turn_time(payload.get(CURRENT_OCCURRED_AT_FIELD))
            try:
                return self.own(
                    context,
                    prompt,
                    f"{self._hook.host}-auto:{session_id}:{turn_id}",
                    current_refs,
                    deadline,
                    gaps,
                    since=since,
                    session_id=session_id,
                )
            finally:
                self._hook._prompt_occurred_at = None

    def _host_entries(self, context, session_id: str | None, remaining: float) -> frozenset[str]:
        """Read only the local host's old snapshot; remote or unverified requests cannot name server files."""
        host = self._hook.host
        if (
            host not in {"claude-code", "codex"}
            or not session_id
            or self._hook.remote_paths
            or not self._hook.call.local_record
            or getattr(self._hook, "_project_identity", "local") == "unverified"
            or (host == "claude-code" and not self._hook._host_working_dir)
        ):
            return frozenset()
        config = self._hook.config
        home = config.home if isinstance(config, SharedClientConfig) else config.config_path.parent
        project = Path(self._hook._host_working_dir or self._hook._project_root or home)
        start_cutoff = time.monotonic() + min(0.2, max(0.0, remaining))
        cached_start: list[float | None] = []

        def start_once() -> float | None:
            if not cached_start:
                cached_start.append(observed_session_start(self._hook.core.storage, context, remaining_seconds=0.05))
            return cached_start[0]

        try:
            memories = read_host_memory(
                host,
                home,
                project=project,
                session_started=None,
                start_reader=start_once,
                deadline=start_cutoff,
            )
            instructions = read_host_instruction_entries(
                host,
                home,
                project=project if (self._hook._host_working_dir or self._hook._project_root) else None,
                start_reader=start_once,
                deadline=start_cutoff,
            )
            return memories | instructions
        except Exception:  # noqa: BLE001 - optional host reading must not prevent recall
            return frozenset()

    @staticmethod
    def _notice(text: str) -> dict[str, Any]:
        return {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": text}}

    def _entry_available(self, context) -> bool:
        """Refuse optional host reads when the entry is paused or its state cannot be checked."""
        try:
            if self._hook.core.entry_state(context)[0] == "paused":
                self._hook.note(_ENTRY_PAUSED)
                return False
            return True
        except (ContractError, sqlite3.Error, OSError, ValueError, RuntimeError):
            return False

    def _packet(self, context, request, options: dict[str, Any], deadline: float):
        """Retry a stale packet with the same host snapshot and the remaining budget."""
        core = self._hook.core
        packet = core.recall_packet(context, request, **options)
        if self._fallback_cancelled():
            return None, None
        preparation = core.prepare_recall_render(context, packet)
        current = getattr(core, "recall_packet_current", None)
        if (
            not self._fallback_cancelled()
            and packet.get("items")
            and callable(current)
            and not current(context, packet)
        ):
            options["deadline_seconds"] = self._hook.remaining(deadline)
            packet = core.recall_packet(context, request, **options)
            if self._fallback_cancelled():
                return None, None
            preparation = core.prepare_recall_render(context, packet)
        return packet, preparation

    def _prepare_own_call(
        self,
        context,
        prompt: str,
        request_id: str,
        current_refs: tuple[str, ...],
        deadline: float,
        since: str | NativeContextBoundary | None,
        session_id: str | None,
    ) -> tuple[RecallRequest, dict[str, Any]] | str | None:
        """Prepare recall options, returning ``None`` if preempted or ``"deadline_exceeded"`` if time ran out."""
        if self._fallback_cancelled():
            return None
        self._ensure_deferred_runtime(deadline)
        if self._fallback_cancelled():
            return None
        remaining = self._hook.remaining(deadline)
        self._hook.diagnostics.recall_vectors = None
        if remaining <= 0:
            return "deadline_exceeded"
        request: RecallRequest = {
            "protocol_version": "1.1",
            "request_id": request_id[:100],
            "query": extract_prompt_recall_query(prompt),
            "mode": "auto",
            "max_items": 6,
            "budget_tokens": AUTOMATIC_PACKET_BUDGET_UNITS,
        }
        entries = self._host_entries(context, session_id, remaining)
        if self._fallback_cancelled():
            return None
        remaining = self._hook.remaining(deadline)
        if remaining <= 0:
            return "deadline_exceeded"
        options: dict[str, Any] = {"current_source_refs": current_refs, "deadline_seconds": remaining}
        if entries:
            options["host_memory_entries"] = entries
        if since is not None or HOSTS[self._hook.host].record_format in transcript.CONTEXT_SINCE_FORMATS:
            options["in_context_since"] = since if since is not None else NativeContextBoundary(None, None)
        populate_recall_context_options(
            self._hook.core,
            context,
            options,
            current_refs=current_refs,
            current_prompt=prompt,
            budget_seconds=remaining,
            actor_context="primary",
            current_occurred_at=getattr(self._hook, "_prompt_occurred_at", None),
        )
        if self._fallback_cancelled():
            return None
        options["deadline_seconds"] = max(0.001, self._hook.remaining(deadline))
        return request, options

    def own(
        self,
        context,
        prompt: str,
        request_id: str,
        current_refs: tuple[str, ...],
        deadline: float,
        gaps: tuple[str, ...],
        *,
        since: str | NativeContextBoundary | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        """Render this turn's automatic recall context, or nothing once the budget is gone.  ``since``: since when the
        asking model still holds this session's own turns, whose items the recall leaves out (``SearchContext``).

        A full private interval returns the one notice before any recall work; a
        read-only one recalls as usual and appends the notice to the context.
        """
        if self._fallback_cancelled() or not self._entry_available(context):
            return {}
        read_mode = getattr(self._hook.core, "private_mode", None)
        mode = read_mode(context) if callable(read_mode) else None
        notice = notice_for_mode(mode) or ""
        if mode == "full":
            return self._notice(notice)
        prepared = self._prepare_own_call(context, prompt, request_id, current_refs, deadline, since, session_id)
        if prepared is None:
            return {}
        if isinstance(prepared, str):
            self._hook.note(prepared)
            return self._notice(notice) if notice else {}
        request, options = prepared
        trace: dict = {}
        self._hook.diagnostics.recall_trace = trace
        try:
            with using_vector_trace(trace), using_current_prompt(prompt):
                packet, preparation = self._packet(context, request, options, deadline)
            if packet is None or preparation is None or self._fallback_cancelled():
                return {}
            return self._render_packet(context, packet, preparation, (trace, deadline, notice, gaps))
        except (ContractError, OSError, RuntimeError, sqlite3.Error) as exc:
            code = getattr(exc, "code", None)
            self._hook.diagnostics.recall_error_detail = error_detail(
                f"{type(exc).__name__}:{code}" if isinstance(code, str) else type(exc).__name__
            )
            self._hook.note("recall_exception", gaps=gaps)
            return self._notice(notice) if notice else {}

    def _render_packet(self, context, packet, preparation, state) -> dict[str, Any]:
        """Account for a fitted packet and render only a still-current result."""
        trace, deadline, notice, gaps = state
        skipped = next((gap for gap in packet.get("gaps", ()) if gap.startswith("auto_recall_skipped:")), None)
        if skipped is not None:
            self._hook.note(skipped, gaps=gaps)
            return self._notice(notice) if notice else {}
        sync_gatekeeper_diagnostics(self._hook.diagnostics, packet, trace)
        without = recall_without_vectors(packet.get("gaps") or ())
        self._hook.diagnostics.recall_vectors = without is None
        if without is not None:
            self._hook.diagnostics.recall_vector_gap = error_detail(without)
        incomplete = recall_incomplete(packet)
        if incomplete is not None:
            # Its vector search may have run, but nothing of it reached the answer: it is ranked as without it, or a
            # hook's own empty answer would beat the entry's server's finished one.
            self._hook.diagnostics.recall_vectors = False
            self._hook.diagnostics.recall_error_detail = error_detail(incomplete)
            self._hook.note("recall_incomplete", gaps=gaps)
        if self._hook.remaining(deadline) <= 0:
            # Nothing of its vector search reached an answer: ranked as with it, this empty answer would beat a
            # server's.
            self._hook.diagnostics.recall_vectors = False
            self._hook.note("deadline_exceeded", gaps=gaps)
            return {}
        trace["vector_packet"] = int(bool(trace.get("vector_finished")) and incomplete is None)
        # In a shared store the model is told which agent it is, so another entry's items read as theirs.
        entry = (
            (self._hook.config.entry_id, self._hook.config.entry_name)
            if isinstance(self._hook.config, SharedClientConfig)
            else None
        )
        text = render_host_recall_context(preparation.canonical_text, context=preparation.context, entry=entry)
        if notice:
            text = f"{text}\n\n{notice}" if text else notice
        if not text:
            return {}
        current = getattr(self._hook.core, "recall_packet_current", None)
        if packet.get("items") and callable(current) and not current(context, packet):
            return self._notice(notice) if notice else {}
        if self._hook.remaining(deadline) <= 0:
            self._hook.diagnostics.recall_vectors = False
            self._hook.note("deadline_exceeded", gaps=gaps)
            return {}
        return self._notice(text)
