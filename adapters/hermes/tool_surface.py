"""Hermes tool JSON boundary, schemas and trusted Core dispatch.

The provider owns session/capture lifecycle. This mixin consumes that trusted
identity and Core port; it never constructs identity from tool arguments.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Mapping
from datetime import tzinfo
from types import SimpleNamespace
from typing import Any, Dict, List

from scope_recall.contracts import ContractError, validate_model_request
from scope_recall.core.handoff import execute as execute_handoff
from scope_recall.core.handoff import tool_schemas as handoff_schemas
from scope_recall.core.read_views import DEFAULT_BUDGET_TOKENS, DEFAULT_MAX_ITEMS
from scope_recall.core.trace import fence_trace_epoch, trace_tool_schema

from ..clients import local_endpoint, store_service
from ..clients.hook_answer import server_own_vector_fault
from ..runtime_wiring import (
    FORGET_GUIDANCE,
    INSPECT_GUIDANCE,
    READ_VIEW_BUDGET_GUIDANCE,
    RECALL_TOOL_GUIDANCE,
    REVISE_GUIDANCE,
    STATUS_GUIDANCE,
)
from ..tool_common import (
    FENCED_ENTITY,
    FENCED_PROFILE,
    FENCED_RECALL,
    MAX_CONTENT,
    MAX_REFS,
    PROTOCOL_VERSION,
    check_protocol,
    envelope,
    fence_epoch,
    note_explicit_recall_fallback,
    revision_ref,
    strict_object,
)
from ..tool_common import (
    request_id as bounded_request_id,
)
from .identity import HermesIdentityError


def _parameters(properties: dict[str, Any], required: list[str], *, version_default: bool = False) -> dict[str, Any]:
    """A tool's parameters: an object of exactly the protocol version, the request id and ``properties``."""
    version: dict[str, Any] = {"type": "string", "const": PROTOCOL_VERSION}
    if version_default:
        version["default"] = PROTOCOL_VERSION
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "protocol_version": version,
            "request_id": {"type": "string", "minLength": 1, "maxLength": 100},
            **properties,
        },
        "required": required,
    }


EXPLICIT_RECALL_SECONDS = 8.0

_HERMES_RECALL_BUDGET_GUIDANCE = (
    "budget_tokens caps the character-calibrated token estimate of the complete canonical "
    "packet, including packet and source metadata (64..8000; recommended 4096 for explicit retrieval). "
    "If a smaller budget hits budget_token_cap or budget_packet_cap, retry once with budget_tokens=4096."
)

_TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "name": "recall",
        "description": RECALL_TOOL_GUIDANCE
        + " Runs the shared bounded read-only recall pipeline. "
        + _HERMES_RECALL_BUDGET_GUIDANCE,
        "parameters": _parameters(
            {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": MAX_CONTENT,
                    "description": "Search query; include specific identifiers, repo/symbol names, or topic terms.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["auto", "current", "history", "as_of", "method"],
                    "description": "current: what holds now. history: what was believed before, with what "
                    "replaced it. as_of: what held at one instant, which requires as_of. "
                    "method: how something is done. auto: background context.",
                },
                "as_of": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 240,
                    "description": "Required by mode as_of, and ignored otherwise. One instant with its offset, "
                    "as memory times are written: 2026-09-17T08:00:00-04:00 or "
                    "2026-09-17T12:00:00Z. A date alone, a space instead of the T, or a time "
                    "without an offset is refused.",
                },
                "max_items": {
                    "type": "integer",
                    "description": "Maximum items to return (higher values spend budget_tokens faster).",
                },
                "budget_tokens": {
                    "type": "integer",
                    "description": _HERMES_RECALL_BUDGET_GUIDANCE,
                },
                "focus_refs": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "maxLength": 240},
                    "description": "Optional prior ref strings to bias relation/claim expansion around.",
                },
            },
            ["protocol_version", "query", "mode", "max_items", "budget_tokens"],
        ),
    },
    {
        "name": "inspect",
        "description": INSPECT_GUIDANCE,
        "parameters": _parameters(
            {
                "ref": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 240,
                    "description": "Object ref (e.g. 'event-...@1', 'claim-...') from auto-injected memory "
                    "or recall(), or a diagnostic_ref from this session.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 24,
                    "default": 24,
                    "description": "Maximum linked evidence/claim items to include (1-24, default 24).",
                },
            },
            ["protocol_version", "ref"],
        ),
    },
    {
        "name": "profile",
        "description": (
            "Read-only categorized current-fact profile for one explicitly named subject. "
            "Uses only admitted consolidated claims; does not dump raw chat or USER.md/MEMORY.md. "
            "Protocol version 1.1. " + READ_VIEW_BUDGET_GUIDANCE
        ),
        "parameters": _parameters(
            {
                "subject": {"type": "string", "minLength": 1, "maxLength": 240},
                "max_items": {"type": "integer", "minimum": 1, "maximum": 30, "default": DEFAULT_MAX_ITEMS},
                "budget_tokens": {"type": "integer", "minimum": 64, "maximum": 8000, "default": DEFAULT_BUDGET_TOKENS},
            },
            ["protocol_version", "subject"],
        ),
    },
    {
        "name": "entity",
        "description": (
            "Read-only exact one-hop entity view. action=probe returns current facts about the subject; "
            "action=related returns direct recorded statements. Incoming matches full scalar value_text only. "
            "No multi-hop traversal or inferred identity merge. Protocol version 1.1. " + READ_VIEW_BUDGET_GUIDANCE
        ),
        "parameters": _parameters(
            {
                "subject": {"type": "string", "minLength": 1, "maxLength": 240},
                "action": {"type": "string", "enum": ["probe", "related"]},
                "direction": {"type": "string", "enum": ["outgoing", "incoming", "both"], "default": "both"},
                "predicate": {"type": "string", "minLength": 1, "maxLength": 240},
                "max_items": {"type": "integer", "minimum": 1, "maximum": 30, "default": DEFAULT_MAX_ITEMS},
                "budget_tokens": {"type": "integer", "minimum": 64, "maximum": 8000, "default": DEFAULT_BUDGET_TOKENS},
            },
            ["protocol_version", "subject", "action"],
        ),
    },
    {
        "name": "revise",
        "description": REVISE_GUIDANCE,
        "parameters": _parameters(
            {
                "target_ref": {"type": "string", "minLength": 1, "maxLength": 240},
                "expected_revision": {"type": "integer", "minimum": 1},
                # What the core takes (``core/mutate.py``): the new value's text, some of the fact's fields, or null
                # to withdraw it.  Gemini refuses a request whose declarations hold an array without ``items``, or
                # ``properties`` beside a type list, which Hermes turns into ``anyOf`` before Gemini reads it.
                "new_value": {"type": ["string", "object", "null"]},
                "conditions": {"type": "array", "items": {"type": "string", "maxLength": MAX_CONTENT}},
                "source_evidence_refs": {
                    "type": "array",
                    "maxItems": MAX_REFS,
                    "items": {"type": "string", "minLength": 1, "maxLength": 240},
                },
                "valid_from": {"type": ["string", "null"]},
            },
            [
                "protocol_version",
                "target_ref",
                "expected_revision",
                "new_value",
                "conditions",
                "source_evidence_refs",
                "valid_from",
            ],
        ),
    },
    {
        "name": "forget",
        "description": FORGET_GUIDANCE,
        "parameters": _parameters(
            {
                "target_refs": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_REFS,
                    "items": {"type": "string", "minLength": 1, "maxLength": 240},
                },
                "mode": {"type": "string", "enum": ["suppress", "delete"]},
                "expected_revisions": {"type": "object", "additionalProperties": {"type": "integer", "minimum": 1}},
                "reason": {"type": "string", "maxLength": 1024},
            },
            ["protocol_version", "target_refs", "mode", "expected_revisions"],
        ),
    },
    {
        "name": "status",
        "description": STATUS_GUIDANCE,
        "parameters": _parameters({}, [], version_default=True),
    },
)
#: Every schema by tool name; the strict boundary reads allowed/required from here.
_SCHEMAS: dict[str, dict[str, Any]] = {
    schema["name"]: schema for schema in (*_TOOL_SCHEMAS, trace_tool_schema(), *handoff_schemas())
}
TOOL_NAMES = frozenset(_SCHEMAS)


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def display_zone() -> tzinfo | None:
    """The zone this Hermes profile's prompt tells its model it is in; ``None`` is this machine's.

    Hermes gives the model the date and its configured zone, not the time of
    day, so a memory's time written in any other zone reads as a wrong hour.
    """
    try:
        from hermes_time import get_timezone  # pyright: ignore[reportMissingImports]
    except ImportError:
        return None
    return get_timezone()


def _resident_deadline_spent(last_reason: Any, detail: Any) -> bool:
    """Whether a resident recall response already consumed its time budget inside the server."""
    if last_reason == "deadline_exceeded":
        return True
    detail_text = str(detail or "")
    if last_reason == "recall_incomplete" and detail_text.startswith("deadline_exceeded"):
        return True
    return last_reason == "recall_exception" and detail_text == "ContractError:DEADLINE_EXCEEDED"


def _interpret_resident_answer(
    adapter: Any, recaller: Any, answered: Any, *, timeout_sentinel: bool
) -> dict[str, Any] | None:
    """Validate a resident recall response, returning a timeout marker when automatic prefetch spent its budget."""
    if answered is None:
        return {"timed_out": True} if timeout_sentinel and recaller.outcome == "late" else None
    result, fields = answered
    last_reason = fields.get("last_reason")
    if timeout_sentinel and _resident_deadline_spent(last_reason, fields.get("recall_error_detail")):
        return {"timed_out": True}
    if not isinstance(result, dict) or not isinstance(result.get("packet"), dict):
        return None
    if last_reason in {"deadline_exceeded", "recall_exception", "recall_incomplete", "no_audience"}:
        return None
    host_runtime = getattr(adapter, "_host_runtime", None)
    runtime_obj = getattr(host_runtime, "runtime", None)
    if runtime_obj is not None and hasattr(runtime_obj, "query_vectors_available"):
        vectors_enabled = bool(runtime_obj.query_vectors_available)
    else:
        vectors_enabled = getattr(getattr(runtime_obj, "config", None), "vector", None) is not None
    has_vectors = bool(getattr(host_runtime, "configured", False)) and vectors_enabled
    if (
        fields.get("recall_vectors") is not True
        and has_vectors
        and server_own_vector_fault(fields.get("recall_vector_gap"))
    ):
        return None
    return result


#: Upper bound on waiting for a cold-started resident server to advertise itself.
_RESIDENT_COLD_WAIT_MAX_S = 2.0
#: Wall-clock budget always kept back for the recall request (or local fallback) after cold wait.
_RESIDENT_COLD_RECALL_RESERVE_S = 1.0
#: Maximum age of a ``resident.start`` stamp for which a concurrent ``"recent"`` caller still waits.
_RESIDENT_RECENT_LAUNCH_WINDOW_S = 5.0


def _recent_launch_still_warming(home: Any, host: str) -> bool:
    """Whether a ``"recent"`` resident launch is still plausibly starting up (avoids repeated 2 s waits after crash)."""
    if local_endpoint.resident_running(home, host):
        return True
    try:
        stamp = local_endpoint.endpoints(home) / "resident.start"
        age = time.time() - stamp.stat().st_mtime
    except (OSError, RuntimeError):
        return False
    return -5.0 <= age < _RESIDENT_RECENT_LAUNCH_WINDOW_S


def _cold_start_hermes_resident(
    identity: Any,
    recaller: Any,
    payload: dict[str, Any],
    current_refs: tuple[str, ...],
    *,
    minutes: int,
    started: float,
    budget_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Start the Hermes resident server on demand when none is listening and retry within a bounded wait."""
    wait_for_endpoint = getattr(recaller, "wait_for_endpoint", None)
    if not callable(wait_for_endpoint):
        return None
    wait_cap = min(_RESIDENT_COLD_WAIT_MAX_S, budget_seconds - _RESIDENT_COLD_RECALL_RESERVE_S)
    if wait_cap <= 0:
        return None
    try:
        env_file = store_service.resident_env_file(
            identity.binding, SimpleNamespace(home=identity.hermes_home, host="hermes")
        )
    except Exception:  # noqa: BLE001 - cold start falls back cleanly if env lookup fails
        env_file = None
    launch = local_endpoint.ensure_resident(identity.hermes_home, "hermes", minutes=minutes, env_file=env_file)
    if launch == "recent" and not _recent_launch_still_warming(identity.hermes_home, "hermes"):
        return None
    if launch not in {"started", "recent", "running"} and not launch.startswith("replaced:"):
        return None
    wait_deadline = min(started + budget_seconds - _RESIDENT_COLD_RECALL_RESERVE_S, time.monotonic() + wait_cap)
    if not wait_for_endpoint(max(0.0, wait_deadline - time.monotonic())):
        return None
    remaining = started + budget_seconds - time.monotonic()
    if remaining <= local_endpoint.ANSWER_MARGIN_SECONDS + 0.5:
        return None
    try:
        return recaller(payload, current_refs, (), remaining)
    except Exception:  # noqa: BLE001 - fall back to direct in-process recall
        return None


def resident_hermes_recall(
    adapter: Any,
    identity: Any,
    context: Any,
    request: Mapping[str, Any],
    *,
    current_refs: tuple[str, ...],
    budget_seconds: float,
    session_id: str | None = None,
    host_memory_entries: frozenset[str] | None = None,
) -> dict[str, Any] | None:
    """Ask the resident process for a read-only Hermes recall, or return None to recall locally.

    Automatic prefetch supplies ``host_memory_entries`` (``prepare_render=True``) inside Hermes' 8 s host ceiling;
    when that call already spent its budget (``late`` or ``deadline_exceeded``), return ``{"timed_out": True}``
    instead of ``None`` so the caller does not run a second multi-second recall locally.
    """
    if getattr(adapter, "_injected_core", False) or getattr(adapter, "_explicit_runtime_config", False):
        return None
    minutes = local_endpoint.resident_minutes(identity.hermes_home, "hermes")
    if budget_seconds <= 0 or minutes <= 0:
        return None
    started = time.monotonic()
    local_endpoint.request_recall(identity.hermes_home, "hermes")
    prepare_render = host_memory_entries is not None
    zone = display_zone()
    scope = identity.scope
    payload: dict[str, Any] = {
        "scope": {
            "platform": scope.platform,
            "user_id": scope.user_id,
            "chat_type": scope.chat_type,
            "chat_id": scope.chat_id,
            "thread_id": scope.thread_id,
            "agent_identity": scope.agent_identity,
            "agent_workspace": scope.agent_workspace,
            "agent_context": scope.agent_context,
            "gateway_session_key": scope.gateway_session_key,
        },
        "session_id": identity.session_id if session_id is None else session_id,
        "user_name": identity.user_name,
        "local_account_principal": identity.local_account_principal,
        "recent_messages": list(context.recent_messages),
        "compacted_at": context.compacted_at,
        "compaction_seq": context.compaction_seq,
        "compaction_epoch": context.compaction_epoch,
        "host_memory_entries": sorted(host_memory_entries) if host_memory_entries else [],
        "zone": getattr(zone, "key", None) if zone is not None else None,
        "request": dict(request),
        "prepare_render": prepare_render,
        "background_without_evidence": prepare_render,
    }
    recaller = local_endpoint.Recaller(identity.hermes_home, "hermes")
    try:
        answered = recaller(payload, current_refs, (), budget_seconds)
    except Exception:  # noqa: BLE001 - fall back to direct in-process recall
        return None
    if answered is None and recaller.outcome == "none":
        answered = _cold_start_hermes_resident(
            identity,
            recaller,
            payload,
            current_refs,
            minutes=minutes,
            started=started,
            budget_seconds=budget_seconds,
        )
    return _interpret_resident_answer(adapter, recaller, answered, timeout_sentinel=prepare_render)


def _unfenced_turn_packet(request_id: str) -> dict[str, Any]:
    """The contract's unavailable recall packet, for a turn that overflowed its source fence.

    The request is valid and nothing failed, so an error would wrongly blame
    the caller (INPUT_INVALID) or storage.  This is the shape the epoch fence
    already delivers when a packet cannot be handed over safely: no items,
    unknown answerability and coverage, and a gap saying why.
    """
    return {
        "protocol_version": PROTOCOL_VERSION,
        "request_id": request_id,
        "status": "unavailable",
        "memory_epoch": None,
        "items": [],
        "gaps": ["current_source_refs_limit"],
        "diagnostic_ref": None,
        "answerability": "unknown",
        "coverage": "unknown",
        "unmet_needs": ["retry_next_turn"],
    }


def _error_output(
    code: str,
    field: str,
    *,
    request_id: str,
    origin: str,
    capability_gaps: tuple[str, ...] = (),
    hint: str | None = None,
) -> str:
    # Error output deliberately carries only the public contract code/field and
    # the refusal's own fixed hint; exception text could disclose a private
    # ref, scope, or filesystem path.
    error = {"code": code, "field": field} if hint is None else {"code": code, "field": field, "hint": hint}
    return _dumps(
        {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": request_id,
            "origin": origin,
            "capability_gaps": list(capability_gaps),
            "error": error,
        }
    )


class HermesToolSurface:
    """Frozen public tool contract, bound to the provider session owner."""

    def _tool_context(self, *, mutation: bool = False):
        """Bind tool calls to initialized Hermes identity, never tool arguments."""

        identity = self._require_identity()
        context = identity.trusted_context(mutation=mutation)
        if mutation and (
            identity.scope.platform != "cli" or context.actor_origin != "human_direct" or identity.read_only
        ):
            # A2A is authenticated as an audience, not attested as an operator.
            # Do this check before decoding target refs so a remote caller gets
            # neither a private-scope lookup nor a ref-dependent error.
            raise ContractError("ACCESS_DENIED", "origin")
        return context

    def _tool_origin_and_gaps(self, *, memory_result: bool = True) -> tuple[str, tuple[str, ...]]:
        identity = self._require_identity()
        origin = "memory_reinjection" if memory_result else identity.trusted_context().actor_origin
        gaps = tuple(
            dict.fromkeys(
                (
                    *identity.runtime_audience.capability_gaps,
                    *self._diagnostics.capability_gaps,
                )
            )
        )
        return origin, gaps

    def _tool_request_id_hint(self, args: object) -> str:
        if isinstance(args, dict):
            value = args.get("request_id")
            if type(value) is str and 1 <= len(value) <= 100:
                return value
        return f"hermes-tool:{uuid.uuid4().hex}"

    def _tool_body(self, args: object, name: str) -> dict[str, Any]:
        """One strict pass per call: the tool's schema keys, the protocol, and a pinned request id."""
        schema = _SCHEMAS[name]["parameters"]
        body = strict_object(args, allowed=frozenset(schema["properties"]), required=frozenset(schema["required"]))
        # status is the only tool whose protocol_version is optional; its
        # schema default applies.  Everywhere else the field is required and
        # strict_object already rejected its absence.
        body.setdefault("protocol_version", PROTOCOL_VERSION)
        check_protocol(body)
        body["request_id"] = bounded_request_id(body, prefix="hermes-tool")
        return body

    def _reply(self, request_id: str, result: object) -> str:
        origin, gaps = self._tool_origin_and_gaps()
        return _dumps(envelope(request_id, result, origin=origin, capability_gaps=gaps, zone=display_zone()))

    def _error_reply(
        self, code: str, field: str, request_id: str, *, memory_result: bool = True, hint: str | None = None
    ) -> str:
        try:
            origin, gaps = self._tool_origin_and_gaps(memory_result=memory_result)
        except (ContractError, HermesIdentityError):
            origin, gaps = "origin_unknown", ()
        return _error_output(code, field, request_id=request_id, origin=origin, capability_gaps=gaps, hint=hint)

    @staticmethod
    def _gate_resident_packet(core: Any, context: Any, packet: dict[str, Any], entry_fence: Any) -> dict[str, Any]:
        """Re-check entry pause and full-privacy fences in the gateway before releasing a resident packet."""
        if not packet.get("items"):
            return packet
        blocked = getattr(core, "_entry_blocked", None)
        if entry_fence is not None and callable(blocked) and blocked(context, entry_fence):
            return {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": packet["request_id"],
                "status": "no_match",
                "memory_epoch": None,
                "items": [],
                "gaps": ["entry_state:paused"],
                "diagnostic_ref": None,
                "answerability": "unknown",
                "coverage": "unknown",
                "unmet_needs": [],
            }
        read_mode = getattr(core, "private_mode", None)
        if callable(read_mode) and read_mode(context) == "full":
            return {
                "protocol_version": PROTOCOL_VERSION,
                "request_id": packet["request_id"],
                "status": "no_match",
                "memory_epoch": None,
                "items": [],
                "gaps": ["private_mode:full"],
                "diagnostic_ref": None,
                "answerability": "unknown",
                "coverage": "unknown",
                "unmet_needs": [],
            }
        return packet

    def _handle_recall(self: Any, args: object) -> str:
        body = self._tool_body(args, "recall")
        with self._lock, self._said_lock:
            identity = self._require_identity()
            context = self._tool_context()
            overflow = self._current_source_refs_overflow
            current_refs = tuple(self._current_source_refs)
            core = self._require_core()
        validate_model_request("recall_request", body, context)
        if overflow:
            # Recalling without every ref of this turn could hand the turn's
            # own sources back; the provider reports the capability gap.
            return self._reply(body["request_id"], _unfenced_turn_packet(body["request_id"]))
        zone = display_zone()
        fence_reader = getattr(core, "_entry_fence", None)
        entry_fence = fence_reader(context) if callable(fence_reader) else None
        started = core.clock.monotonic()
        resident = resident_hermes_recall(
            self,
            identity,
            context,
            body,
            current_refs=current_refs,
            budget_seconds=EXPLICIT_RECALL_SECONDS,
        )
        if resident is not None:
            packet = fence_epoch(
                resident["packet"],
                core.memory_epoch(context),
                FENCED_RECALL,
                retracted=lambda since: core.memory_retracted_since(context, since),
            )
            packet = self._gate_resident_packet(core, context, packet, entry_fence)
            note_explicit_recall_fallback(packet, budget_tokens=body.get("budget_tokens"))
            return self._reply(body["request_id"], packet)
        remaining = max(0.5, EXPLICIT_RECALL_SECONDS - max(0.0, core.clock.monotonic() - started))
        packet = core.recall_packet(
            context,
            body,
            current_source_refs=current_refs,
            # Explicit tool calls share one bounded deep-search ceiling across resident and fallback.
            # Auto mode is still clamped by the trusted CoreConfig budget.
            deadline_seconds=remaining,
            zone=zone,
            # Lookup intent remains explicit even when the requested mode is auto.
            background_without_evidence=False,
        )
        original_packet = packet
        packet = fence_epoch(
            packet,
            core.memory_epoch(context),
            FENCED_RECALL,
            retracted=lambda since: core.memory_retracted_since(context, since),
        )
        release = getattr(core, "release_recall_packet", None)
        if callable(release):
            packet = release(context, packet, original=original_packet)
        note_explicit_recall_fallback(packet, budget_tokens=body.get("budget_tokens"))
        return self._reply(body["request_id"], packet)

    def _handle_inspect(self, args: object) -> str:
        body = self._tool_body(args, "inspect")
        ref, revision = revision_ref(body["ref"])
        limit = body.get("limit", 24)
        if type(limit) is not int or not 1 <= limit <= 24:
            raise ContractError("INPUT_INVALID", "limit")
        context = self._tool_context()
        inspected = self._require_core().inspect_object(context, ref, revision, limit=limit)
        result = {
            "kind": inspected.kind,
            "ref": inspected.ref,
            "revision": inspected.revision,
            "value": inspected.value,
            "memory_epoch": inspected.memory_epoch,
        }
        if inspected.gaps:
            result["gaps"] = list(inspected.gaps)
        return self._reply(body["request_id"], result)

    def _handle_profile(self, args: object) -> str:
        body = self._tool_body(args, "profile")
        body.setdefault("max_items", DEFAULT_MAX_ITEMS)
        body.setdefault("budget_tokens", DEFAULT_BUDGET_TOKENS)
        context = self._tool_context()
        core = self._require_core()
        view = core.profile(context, body)
        view = fence_epoch(
            view,
            core.status(context).memory_epoch,
            FENCED_PROFILE,
            retracted=lambda since: core.memory_retracted_since(context, since),
        )
        return self._reply(body["request_id"], view)

    def _handle_entity(self, args: object) -> str:
        body = self._tool_body(args, "entity")
        body.setdefault("max_items", DEFAULT_MAX_ITEMS)
        body.setdefault("budget_tokens", DEFAULT_BUDGET_TOKENS)
        context = self._tool_context()
        core = self._require_core()
        view = core.entity(context, body)
        view = fence_epoch(
            view,
            core.status(context).memory_epoch,
            FENCED_ENTITY,
            retracted=lambda since: core.memory_retracted_since(context, since),
        )
        return self._reply(body["request_id"], view)

    def _handle_trace(self, args: object) -> str:
        body = self._tool_body(args, "trace")
        context = self._tool_context()
        core = self._require_core()
        view = core.trace(context, body)
        view = fence_trace_epoch(
            view, core.status(context).memory_epoch, retracted=lambda since: core.memory_retracted_since(context, since)
        )
        return self._reply(body["request_id"], view)

    def _handle_revise(self: Any, args: object) -> str:
        context = self._tool_context(mutation=True)
        retry_id = args.get("request_id") if isinstance(args, dict) else None
        body = self._tool_body(args, "revise")
        call_id = body.pop("request_id")
        validate_model_request("revise_request", body, context)
        context = self._native_requests.context(self, context)
        return self._reply(call_id, self._require_core().revise(context, body, request_id=retry_id))

    def _handle_forget(self: Any, args: object) -> str:
        context = self._tool_context(mutation=True)
        body = self._tool_body(args, "forget")
        call_id = body.pop("request_id")
        validate_model_request("forget_request", body, context)
        context = self._native_requests.context(self, context)
        return self._reply(call_id, self._require_core().forget(context, body))

    def _handle_status(self, args: object) -> str:
        body = self._tool_body({} if args is None else args, "status")
        context = self._tool_context()
        identity = self._require_identity()
        result = {
            "status": self._require_core().status(context),
            "session": identity.session_id,
            "agent_id": identity.scope.agent_identity,
            "workspace": identity.scope.agent_workspace,
            "installation_id": identity.binding.installation_id,
            "platform": identity.scope.platform,
            "chat_type": identity.scope.chat_type,
            "chat_id": identity.scope.chat_id,
            "thread_id": identity.scope.thread_id,
            # Host calls this session did not take, or took past the host's timeout (``HostBackpressure.busy``).
            "host_backpressure": self._calls.counts(),
        }
        return self._reply(body["request_id"], result)

    def _handle_handoff(self: Any, args, action):
        """Bind agent reports to the provider entry, retaining subagent write restrictions."""
        body = self._tool_body(args, "handoff_" + action)
        identity = self._require_identity()
        if action != "list" and identity.read_only:
            raise ContractError("ACCESS_DENIED", "read_only")
        context = identity.trusted_context(mutation=action != "list")
        payload = (
            body["report"]
            if action == "write"
            else {k: v for k, v in body.items() if k not in {"protocol_version", "request_id"}}
        )
        return self._reply(body["request_id"], execute_handoff(self._require_core(), context, action, payload))

    _HANDLERS = {
        "handoff_write": lambda self, args: self._handle_handoff(args, "write"),
        "handoff_list": lambda self, args: self._handle_handoff(args, "list"),
        "handoff_accept": lambda self, args: self._handle_handoff(args, "accept"),
        "handoff_cancel": lambda self, args: self._handle_handoff(args, "cancel"),
        "recall": _handle_recall,
        "inspect": _handle_inspect,
        "profile": _handle_profile,
        "entity": _handle_entity,
        "trace": _handle_trace,
        "revise": _handle_revise,
        "forget": _handle_forget,
        "status": _handle_status,
    }

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs: Any) -> str:
        """Dispatch frozen v1.1 tools through the existing Core boundary."""

        del kwargs  # Hermes 0.21.0 dispatch supplies only function name and args.
        request_id = self._tool_request_id_hint(args)
        handler = self._HANDLERS.get(tool_name) if type(tool_name) is str else None
        if handler is None:
            return self._error_reply("INPUT_INVALID", "tool_name", request_id, memory_result=False)
        try:
            return handler(self, args)
        except ContractError as exc:
            return self._error_reply(exc.code, exc.field, request_id, hint=exc.hint)
        except HermesIdentityError:
            return _error_output("ACCESS_DENIED", "identity", request_id=request_id, origin="origin_unknown")
        except (OSError, RuntimeError):
            # Do not expose exception text, refs, paths, or storage details.
            return _error_output("STORAGE_UNAVAILABLE", "storage", request_id=request_id, origin="origin_unknown")

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        # Hermes retains the returned schema objects; return fresh objects so
        # host-side mutation cannot alter the adapter's contract for later runs.
        return tool_schemas()


def tool_schemas() -> list[dict[str, Any]]:
    """Return fresh public Hermes schemas for local and remote provider registration."""
    return [*json.loads(json.dumps(_TOOL_SCHEMAS, ensure_ascii=False)), trace_tool_schema(), *handoff_schemas()]
