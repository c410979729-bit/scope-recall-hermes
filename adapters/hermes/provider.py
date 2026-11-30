"""Hermes MemoryProvider adapter that delegates recall/capture to the core boundary."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
from typing import Any, cast

from scope_recall.contracts import ContractError
from scope_recall.core import MemoryCore
from scope_recall.core.deadline import fits
from scope_recall.core.deadline import remaining_seconds as request_remaining_seconds

from ..clients.hermes_resident import bounded_hermes_host_memory, bounded_hermes_prompt
from . import prefetch as prefetch_flow
from .backpressure import HostBackpressure
from .boundary import (
    SourceObservationLedger,
)
from .capture import CAPTURE_TIMEOUT_S, CaptureWriter
from .capture_retry import SHUTDOWN_RETRY_SECONDS, CaptureRetry
from .identity import HermesIdentity, HermesIdentityError
from .outcomes import TurnOutcomeTracker
from .protocol import PublicMemoryProvider
from .request_binding import NativeRequests
from .runtime_wiring import TrustedHostRuntime
from .session_binding import SessionBinding
from .tool_surface import HermesToolSurface
from .turn_capture import TurnCapture, steer_deadline
from .worker import AdapterWorker

_log = logging.getLogger(__name__)

#: Hard ceiling for an input observation hook when the caller supplies no host callback deadline.
_INPUT_OBSERVATION_CEILING_S = 20.0
#: What a shutdown waits for captures whose store I/O runs without the adapter lock.  A tool result's write took
#: 1.4-4.4 s on a busy shared store, past its own ``CAPTURE_TIMEOUT_S`` budget; 10 s covers that.
_CAPTURE_DRAIN_WAIT_S = 10.0
_DELIVERY_RESERVE_S = 0.02


@dataclass(frozen=True)
class _PrefetchWindow:
    """The host clock deadline for one prefetch invocation."""

    deadline: float

    def remaining(self) -> float:
        """Cap delivery by both the prefetch ceiling and any transport deadline."""
        remaining = self.deadline - prefetch_flow.time.monotonic()
        request_left = request_remaining_seconds()
        return remaining if request_left is None else min(remaining, request_left)


class _DeliveryStorage:
    """Check the host deadline inside the confirmation transaction, before commit."""

    def __init__(self, storage, window: _PrefetchWindow) -> None:
        self._storage = storage
        self._window = window

    def __getattr__(self, name: str) -> Any:
        return getattr(self._storage, name)

    @contextmanager
    def write(self, context, *, remaining_seconds=None):
        """Roll back confirmation if validation and accounting consume the delivery reserve."""
        with self._storage.write(context, remaining_seconds=remaining_seconds) as tx:
            yield tx
            if self._window.remaining() <= _DELIVERY_RESERVE_S:
                raise ContractError("DEADLINE_EXCEEDED", "hermes_delivery")


class _TimedDelivery:
    """Supply Prefetch's final preparation and confirmation with one wall-clock budget."""

    def __init__(self, core, window: _PrefetchWindow) -> None:
        self._core = core
        self._window = window
        self.clock = core.clock

    def prepare_session_injection(self, context, text, *, remaining_seconds, **options):
        """Leave room for confirmation after fitting the actual response."""
        left = self._window.remaining() - _DELIVERY_RESERVE_S
        if left <= 0:
            raise ContractError("DEADLINE_EXCEEDED", "hermes_delivery")
        return self._core.prepare_session_injection(
            context, text, remaining_seconds=min(left, remaining_seconds), **options
        )

    def confirm_session_brief(self, context, brief, *, remaining_seconds):
        """Confirm only while the host still has time to receive the selected text."""
        left = self._window.remaining() - _DELIVERY_RESERVE_S
        if left <= 0:
            return "brief_safety_unconfirmed"
        core = self._core
        if isinstance(core, MemoryCore):
            # Share the prepared fences and diagnostics, with a request-local view of the writer.
            core = copy(core)
            cast(Any, core).storage = _DeliveryStorage(core.storage, self._window)
        return core.confirm_session_brief(context, brief, remaining_seconds=min(left, remaining_seconds))


class _HermesPrefetch(prefetch_flow.Prefetch):
    """Bind native briefing and confirmation to the ordinary Prefetch flow."""

    def __init__(self, adapter: ScopeRecallHermesAdapter) -> None:
        super().__init__(adapter)
        self._window: ContextVar[_PrefetchWindow | None] = ContextVar("hermes_prefetch_window", default=None)

    def recall(self, query: str, *, session_id: str = "", hook_started_at: float | None = None) -> str:
        """Bound long queries before constructing the request and keep the host's original deadline."""
        started = prefetch_flow.time.monotonic() if hook_started_at is None else hook_started_at
        window = _PrefetchWindow(started + prefetch_flow._PREFETCH_BUDGET_S)
        if window.remaining() <= _DELIVERY_RESERVE_S:
            return ""
        token = self._window.set(window)
        try:
            query = bounded_hermes_prompt(query) if type(query) is str else query
            return super().recall(query, session_id=session_id, hook_started_at=hook_started_at)
        finally:
            self._window.reset(token)

    def _brief(self, core, context, generation):
        """Prepare the session brief against the verified native memory present at session start."""
        window = self._window.get()
        if window is None:
            return super()._brief(core, context, generation)
        identity = self._adapter._require_identity()
        session_id = context.session_id
        if context.entry_id is not None:
            session_id = session_id.removeprefix(f"{context.entry_id}:")
        try:
            entries = prefetch_flow.read_host_memory(
                "hermes",
                identity.hermes_home,
                project=identity.hermes_home,
                session_started=None,
                session_id=session_id,
                deadline=time.monotonic() + window.remaining() - _DELIVERY_RESERVE_S,
            )
        except Exception:  # noqa: BLE001 - the native snapshot is optional.
            entries = frozenset()
        left = min(0.2, window.remaining() - _DELIVERY_RESERVE_S)
        empty = {"text": "", "tokens": 0, "elapsed_ms": 0}
        if left <= 0 or not self._adapter._brief_lock.acquire(timeout=left):
            return empty
        try:
            left = min(0.2, window.remaining() - _DELIVERY_RESERVE_S)
            if left <= 0:
                return empty
            brief = core.session_brief(
                context,
                deliver=True,
                compact=bool(generation),
                remaining_seconds=left,
                defer_confirmation=True,
                host_memory_entries=bounded_hermes_host_memory(entries),
            )
            if brief.get("delivery_reason") == "entry_state:paused":
                diagnostics = self._adapter._diagnostics
                diagnostics.capability_gaps = (*diagnostics.capability_gaps, "entry_state:paused")
            brief["_generation"] = generation
            return brief
        except (ContractError, sqlite3.Error, OSError, ValueError):
            return empty
        finally:
            self._adapter._brief_lock.release()

    def _confirm(self, core, context, session, turn, briefing, text, started, *, request_id=None):
        """Preserve the selected response once confirmed, within the host's release window."""
        window = self._window.get()
        if window is None:
            return super()._confirm(core, context, session, turn, briefing, text, started, request_id=request_id)
        left = window.remaining() - _DELIVERY_RESERVE_S
        if left <= 0 or not self._adapter._lock.acquire(timeout=left):
            return ""
        try:
            delivery = _TimedDelivery(core, window)
            return super()._confirm(delivery, context, session, turn, briefing, text, started, request_id=request_id)
        finally:
            self._adapter._lock.release()

    def _local_recall(self, core, context, request, *, current_refs, turn_context, deadlines):
        """Apply the same host snapshot bounds as the resident ingress."""
        host_options, *rest = turn_context
        if entries := host_options.get("host_memory_entries"):
            host_options = {**host_options, "host_memory_entries": bounded_hermes_host_memory(entries)}
        return super()._local_recall(
            core, context, request, current_refs=current_refs, turn_context=(host_options, *rest), deadlines=deadlines
        )


def _participating_session(*, empty=None):
    """Skip lifecycle hooks for unbound or uninitialized sessions, preserving each hook's empty return value.

    Initialization itself still raises so misconfigurations are reported; subsequent turn callbacks
    cannot borrow an earlier session's identity or fail every turn after ``initialize`` was refused.
    """

    def decorate(method):
        @wraps(method)
        def guarded(self, *args, **kwargs):
            if self._unbound_session or not self._initialized:
                return empty
            return method(self, *args, **kwargs)

        return guarded

    return decorate


def _serialized_host_event(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._lock, self._calls.holding(method.__name__):
            return method(self, *args, **kwargs)

    return _participating_session()(guarded)


def _memory_provider_base():
    try:
        from agent.memory_provider import MemoryProvider  # pyright: ignore[reportMissingImports]
    except ImportError:
        return PublicMemoryProvider
    return MemoryProvider


_MemoryProviderBase = _memory_provider_base()


@dataclass
class AdapterDiagnostics:
    injection_tokens: int = 0
    injection_format: str = "json"
    injection_refs: tuple[tuple[str, str, int], ...] = ()
    session_tokens: int = 0
    injection_token_cap: int = 0
    session_token_cap: int | None = None
    delivery_reason: str | None = None
    last_prefetch_request_id: str | None = None
    last_prefetch_skip_reason: str | None = None
    last_render_ref: str | None = None
    unsupported_fields: dict[str, str] | None = None
    pending_outcome_gaps: tuple[str, ...] = ()
    capability_gaps: tuple[str, ...] = ()
    capture_failures: tuple[str, ...] = ()
    #: Replacement spans observed by this adapter, without credential text.
    masked_secret_count: int = 0
    pending_capture_identities: tuple[str, ...] = ()
    durable_pending_captures: int | None = None
    current_source_refs: tuple[str, ...] = ()
    shutdown_state: dict[str, int | str] | None = None
    #: Host calls this session did not take or took too long for, by kind: a hook or a prefetch that would have
    #: waited past its bound (``post_tool_call``, ``prefetch``), a hook that ran past the host's timeout
    #: (``post_tool_call_overran``).
    host_backpressure: dict[str, int] | None = None


class ScopeRecallHermesAdapter(HermesToolSurface, _MemoryProviderBase):  # pyright: ignore[reportGeneralTypeIssues]
    """Bounded public adapter: one prefetch recall path, capture at the DTO boundary."""

    PROVIDER_NAME = "scope-recall"

    def __init__(
        self,
        *,
        core: MemoryCore | None = None,
        host_runtime: TrustedHostRuntime | None = None,
        clock: Any | None = None,
        setup: Any | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._brief_lock = threading.Lock()
        self._brief_compactions: dict[str, int] = {}
        self._brief_sequences: dict[str, int] = {}
        self._brief_epoch = uuid.uuid4().hex
        self._brief_compaction_times: dict[str, str] = {}
        #: Guards turn identities, opener records, current refs and completed-message caches, never across I/O:
        #: ``post_llm_call`` runs before Hermes sends the reply and must not wait behind a capture.
        self._said_lock = threading.RLock()
        self._identity: HermesIdentity | None = None
        self._injected_core = core is not None or host_runtime is not None or clock is not None
        self._explicit_runtime_config = False
        self._host_runtime = host_runtime
        self._core = host_runtime.core if host_runtime is not None else core
        self._clock = clock
        # Registration supplies the operator workflow; runtime capture never imports maintenance.
        self._setup = setup
        self._worker = AdapterWorker()
        self._ledger = SourceObservationLedger()
        self._outcomes = TurnOutcomeTracker()
        self._turn_counter = 0
        self._active_turn_id = ""
        #: What the assistant showed between tool calls, and when, by turn: read at ``post_llm_call`` on the
        #: host's thread and written by ``sync_turn`` on its memory worker, where a write may wait.
        self._interim_said: dict[str, tuple[tuple[str, str | None], ...]] = {}
        #: What the person sent while a turn ran (Hermes' steers), and when, by turn; kept like ``_interim_said``.
        self._steer_said: dict[str, tuple[Any, ...]] = {}
        #: The names of the steers this process wrote (``TurnCapture._write_steers``), oldest first.
        self._steers_written: dict[str, None] = {}
        #: Turns whose opener was durably captured, explicitly refused for privacy, or excluded as a control:
        #: after a compression switches the session id
        #: mid-turn, ``sync_turn`` would store it again under the new session's key.
        self._user_captured_turns: dict[str, None] = {}
        #: Each turn's opener origin and observed text variants, guarded like ``_user_captured_turns``.
        self._opener_origins: dict[str, tuple[tuple[str, ...], str]] = {}
        self._session_watermark = 0
        self._current_source_refs: list[str] = []
        #: This turn captured more sources than the fence holds; recall stays
        #: off until the refs reset rather than run with an incomplete fence.
        self._current_source_refs_overflow = False
        self._current_task_message = ""
        # Per-turn receipt counts survive tool diagnostic updates without retaining source text.
        self._private_span_receipts: dict[tuple[str, str], int] = {}
        self._pending_private_receipt: tuple[str, str] | None = None
        self._retry = CaptureRetry(self)
        self._writer = CaptureWriter(self)
        self._turns = TurnCapture(self)
        self._native_requests = NativeRequests()
        self._prefetch = _HermesPrefetch(self)
        self._binding = SessionBinding(self)
        self._calls = HostBackpressure(self)
        self._diagnostics = AdapterDiagnostics()
        #: What the last worker launch attempt added to capability_gaps.
        self._worker_launch_gaps: tuple[str, ...] = ()
        self._initialized = False
        #: A valid installation's scheduled session with no person behind it.
        #: Keep it distinct from a failed initialization: only this case is quiet.
        self._unbound_session = False
        #: Which call holds ``_lock``, since when, on which thread: read without the lock, to say what a call that
        #: could not wait was waiting for.
        self._holder: tuple[str, float, int] | None = None
        #: ``host_backpressure``, counted under ``_said_lock``: never across I/O.
        self._backpressure: dict[str, int] = {}
        #: Held by ``sync_turn`` for the whole turn, which takes ``_lock`` only around each capture: a shutdown waits
        #: for it (``shutdown``).
        self._sync_lock = threading.RLock()
        #: Captures whose store I/O runs without ``_lock`` (``CaptureWriter.write(release=True)``), and the condition a
        #: shutdown waits on until none is left: a tool hook's capture is not covered by ``_sync_lock``.
        self._captures_in_flight = 0
        self._captures_done = threading.Condition(self._lock)
        #: The turn id of a ``pre_llm_call`` this session was too busy to take, for the turn's start
        #: (``on_turn_start``); written without ``_lock`` by the skipped hook.

    @property
    def name(self) -> str:
        return self.PROVIDER_NAME

    @property
    def diagnostics(self) -> AdapterDiagnostics:
        with self._said_lock:
            self._merge_gaps(self._turns.capture_gaps)
            self._diagnostics.current_source_refs = tuple(self._current_source_refs)
        pending = self._retry.pending_identities()
        self._diagnostics.pending_capture_identities = tuple(f"{key}@{revision}" for key, revision in pending)
        self._diagnostics.durable_pending_captures = self._retry.durable_pending_count()
        self._diagnostics.host_backpressure = self._calls.counts() or None
        return self._diagnostics

    def is_available(self) -> bool:
        if self._identity is None:
            from pathlib import Path

            from .shared_entries import load_binding_for_home

            try:
                from hermes_constants import get_hermes_home  # pyright: ignore[reportMissingImports]
            except ImportError:
                import os

                home = Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes")
            else:
                home = get_hermes_home()
            try:
                manifest = load_binding_for_home(home)
            except (HermesIdentityError, OSError, ValueError):
                return False
            return (manifest.data_directory / "memory.sqlite3").is_file()
        manifest_path = self._identity.manifest.data_directory / "installation.json"
        db_path = self._identity.manifest.data_directory / "memory.sqlite3"
        return manifest_path.is_file() and db_path.is_file()

    def unavailable_reason(self) -> str:
        if self.is_available():
            return ""
        return "Scope Recall is not bound to a usable store; run hermes memory setup and select scope-recall."

    def post_setup(self, hermes_home: str, config: dict) -> None:
        """Let the host wizard run the ordinary noninteractive setup before activating the provider."""
        if self._setup is None:
            raise ValueError("Use the registered Scope Recall plugin with hermes memory setup.")
        self._setup(hermes_home, config)

    def initialize(self, session_id: str, **kwargs) -> None:
        """Bind the session Hermes opens (``SessionBinding.bind``)."""
        self._binding.bind(session_id, **kwargs)

    def _require_identity(self) -> HermesIdentity:
        if self._unbound_session or self._identity is None or not self._initialized:
            raise HermesIdentityError("adapter is not initialized")
        return self._identity

    def _require_core(self) -> MemoryCore:
        if self._core is None:
            raise HermesIdentityError("adapter core is unavailable")
        return self._core

    def _utc_now(self) -> str:
        if self._clock is not None and hasattr(self._clock, "utc_now"):
            return self._clock.utc_now()
        return datetime.now(UTC).isoformat().replace("+00:00", "Z")

    def _recording_command(self, context, command: str, turn_id: str) -> None:
        """Apply an attested CLI recording command; remote replay supplies a durable command fence."""
        from scope_recall.core import private

        core = self._require_core()
        if command == "pause":
            private.open_interval(core.storage, core.clock, context, target="session", session=context.session_id)
        else:
            private.close_interval(core.storage, core.clock, context, target="session", session=context.session_id)

    def _effective_session_id(self, session_id: str) -> str:
        identity = self._require_identity()
        return session_id or identity.session_id

    def _merge_gaps(self, *groups: tuple[str, ...]) -> None:
        values = list(self._diagnostics.pending_outcome_gaps)
        for group in groups:
            values.extend(group)
        merged = tuple(dict.fromkeys(values))[-128:]
        self._diagnostics.pending_outcome_gaps = merged

    @_participating_session(empty="")
    def prefetch(self, query: str, *, session_id: str = "", hook_started_at: float | None = None) -> str:
        """Recall for this turn, using the server request's clock origin when forwarded."""
        return self._prefetch.recall(query, session_id=session_id, hook_started_at=hook_started_at)

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        return None

    @_serialized_host_event
    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        self._turns.start(turn_number, message, **kwargs)
        self._keep_long_task_message(message)

    def _keep_long_task_message(self, message: object) -> None:
        """Retain the bounded recall view while capture and turn binding use the original message."""
        if type(message) is str and len(message) > 8192:
            self._current_task_message = bounded_hermes_prompt(message)

    @_participating_session()
    def observe_pre_llm(self, **kwargs) -> None:
        """Capture the host's opening message and typed steers through the shared input pipeline."""
        self._observe_input("pre_llm_call", kwargs)

    @_participating_session()
    def observe_pre_api_request(self, **kwargs) -> None:
        """Observe the request's UUID and typed user messages through the shared input pipeline."""
        self._observe_input("pre_api_request", kwargs)

    def _observe_input(
        self, event: str, kwargs: dict, *, wait=None, deadline: float | None = None, selected=None
    ) -> None:
        """Process current input under one bounded lock hold, then write typed steers within ``deadline``.

        Every lock acquisition and store write inside the hook shares a finite wall-clock ceiling inside Hermes'
        callback timeout. Unfinished opener writes degrade to the durable retry buffer, and skipped steers remain in
        conversation history for ``post_llm_call``, ``on_pre_compress``, ``sync_turn`` and ``on_session_end``.
        """
        if self._unbound_session or not self._initialized:
            return
        effective_deadline = time.monotonic() + _INPUT_OBSERVATION_CEILING_S if deadline is None else deadline
        remaining_wait = max(0.0, effective_deadline - time.monotonic())
        lock_wait = remaining_wait if wait is None else min(wait, remaining_wait)
        if not self._lock.acquire(timeout=lock_wait):
            self._calls.busy(event, kwargs)
            return
        try:
            if self._unbound_session or not self._initialized or (selected is not None and not selected()):
                return
            holder = "observe_pre_llm" if event == "pre_llm_call" else "observe_pre_api_request"
            with self._calls.holding(holder):
                observer = self._turns.pre_llm if event == "pre_llm_call" else self._turns.pre_api
                current = observer(deadline=effective_deadline, **kwargs)
                if current and event == "pre_llm_call":
                    self._keep_long_task_message(kwargs.get("user_message"))
                identity = self._require_identity()
        finally:
            self._lock.release()
        if current and time.monotonic() < effective_deadline:
            self._turns.steers(
                kwargs.get("conversation_history"),
                session_id=str(kwargs.get("session_id") or ""),
                hook=event,
                deadline=min(steer_deadline(), effective_deadline),
                lock_deadline=effective_deadline,
                bound=identity,
                typed_only=True,
            )
        elif current:
            self._merge_gaps(("capture_gap:input_hook_deadline",))

    @_serialized_host_event
    def observe_post_tool_call(self, **kwargs) -> None:
        self._turns.tool_result(**kwargs)

    @_participating_session()
    def _observe_post_tool_call(self, **kwargs) -> None:
        """A tool result, for ``hooks``, which holds ``_lock`` exactly once (``TurnCapture.tool_result``)."""
        self._turns.tool_result(**kwargs)

    @_serialized_host_event
    def observe_api_request_error(self, **kwargs) -> None:
        self._turns.request_error(**kwargs)

    @_participating_session()
    def observe_post_llm_call(self, **kwargs) -> None:
        self._turns.post_llm(**kwargs)

    @_participating_session()
    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: list[dict[str, Any]] | None = None,
    ) -> None:
        """Write the finished turn (``TurnCapture.sync``); one turn at a time, and a shutdown waits for it."""
        if not self._initialized:
            return
        with self._sync_lock:
            self._turns.sync(user_content, assistant_content, session_id=session_id, messages=messages)

    @_serialized_host_event
    def on_memory_write(self, action: str, target: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        """Mirror the native file write using its reported writer, without owner attestation."""
        from .native_memory import record_memory_write

        record_memory_write(self, action, target, content, metadata)

    @_participating_session()
    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        if not self._initialized:
            return
        # One capture pass (``steer_deadline``) for the steers and the retry inside ``end``. The steers' store
        # I/O runs without the lock; ``end`` then holds it, serialized with shutdown, and never drains. The worker
        # start in ``end`` keeps its own budget and is not this pass.
        deadline = steer_deadline()
        self._turns.steers(messages, hook="on_session_end", deadline=deadline)
        with self._lock:
            self._binding.end(messages, deadline=deadline)

    @_serialized_host_event
    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs,
    ) -> None:
        """Speak for the session Hermes switched to (``SessionBinding.switch``)."""
        self._binding.switch(
            new_session_id, parent_session_id=parent_session_id, reset=reset, rewound=rewound, **kwargs
        )

    @_participating_session(empty="")
    def on_pre_compress(self, messages: list[dict[str, Any]], **kwargs) -> str:
        # One budget for the hook's captures: what the retry pass leaves of it is the steers'.
        deadline = steer_deadline()
        with self._lock, self._calls.holding("on_pre_compress"):
            if kwargs:
                self._diagnostics.unsupported_fields = {
                    **(self._diagnostics.unsupported_fields or {}),
                    "on_pre_compress_kwargs": "ignored_in_bounded_slice",
                }
            self._retry.write_observed(deadline=deadline)
            self._binding.bounded_message_gaps(messages, hook="on_pre_compress")
            session = self._effective_session_id(str(kwargs.get("session_id") or ""))
            sequence = self._brief_sequences.get(session, 0) + 1
            self._brief_sequences[session] = sequence
            self._brief_compactions[session] = sequence
            clock = self._core.clock if self._core is not None else self._clock
            self._brief_compaction_times[session] = (
                clock.utc_now() if clock is not None else datetime.now(UTC).isoformat()
            )
        # The compression takes the steers it summarizes out of the conversation; the turn's end would not find them.
        # Written outside the hook's hold of the lock, so their store I/O runs without it.
        self._turns.steers(
            messages, session_id=str(kwargs.get("session_id") or ""), hook="on_pre_compress", deadline=deadline
        )

        with self._lock, self._calls.holding("on_pre_compress"):
            self._binding.wake_worker()
        return ""

    def shutdown(self) -> None:
        from .hooks import unregister_adapter

        # Drop global hook routing immediately so an evicted speaker's background drain cannot
        # compete with a newly bound speaker on the same session while ``sync_turn`` finishes.
        unregister_adapter(self)
        # A turn being written is finished first (``sync_turn``), as if it held the adapter lock throughout, and so
        # is a tool hook's capture whose store I/O runs without the lock, for at most ``_CAPTURE_DRAIN_WAIT_S``: its
        # bookkeeping needs the session it was said in.  One still writing after that is counted, not waited out.
        with self._sync_lock, self._lock:
            unregister_adapter(self)
            deadline = time.monotonic() + _CAPTURE_DRAIN_WAIT_S
            while self._captures_in_flight and time.monotonic() < deadline:
                self._captures_done.wait(max(0.0, deadline - time.monotonic()))
            still_writing = self._captures_in_flight
            # What the buffer still holds is written once more, in the time the drain left and at least a capture's.
            # What that pass cannot store is kept on disk for replay at the next start.
            # An evicted agent keeps its adapter without a shutdown; the retry thread writes its buffer.
            self._binding.stop_ingress_replay()
            self._retry.wake.set()
            seconds = min(SHUTDOWN_RETRY_SECONDS, max(CAPTURE_TIMEOUT_S, deadline - time.monotonic()))
            pass_deadline = time.monotonic() + seconds
            pending, kept_on_disk = self._retry.finish(seconds=seconds)
            # Read only while one more store call fits the pass's time (``fits``): a count is not worth running past it.
            durable_pending = (
                self._retry.durable_pending_count(remaining_seconds=pass_deadline - time.monotonic())
                if fits(pass_deadline, self._retry.last_took)
                else None
            )
            state = self._worker.shutdown()
            if self._host_runtime is not None:
                self._host_runtime.close()
                self._host_runtime = None
            if pending:
                # Observed but neither stored nor on disk: still being written, or kept nowhere.
                unpersisted = len(pending) - kept_on_disk
                state = {
                    **state,
                    "pending_captures": len(pending),
                    "pending_capture_status": "unpersisted" if unpersisted else "kept_on_disk",
                    "pending_capture_durability": "memory_only" if unpersisted else "on_disk",
                }
                if kept_on_disk:
                    state["kept_on_disk_captures"] = kept_on_disk
                if unpersisted:
                    self._merge_gaps(("capability_gap:durable_capture_ingress_unavailable",))
            if self._diagnostics.capture_failures:
                state = {
                    **state,
                    "capture_failures": len(self._diagnostics.capture_failures),
                }
            if durable_pending:
                state.update(durable_pending_captures=durable_pending, durable_capture_status="queued_in_sqlite")
            elif durable_pending is None:
                state["durable_capture_status"] = "unknown"
            for kind, count in self._calls.counts().items():
                state[f"host_backpressure:{kind}"] = count
            if still_writing:
                state["captures_still_writing"] = still_writing
            self._diagnostics.shutdown_state = state
            self._turns.reset_binding()
            self._initialized = False
