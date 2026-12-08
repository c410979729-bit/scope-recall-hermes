from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import UTC, datetime, timedelta
from functools import cache
from ipaddress import ip_address
from pathlib import Path
from typing import Literal, NotRequired, TypedDict, cast, get_args

from jsonschema import Draft202012Validator, FormatChecker

from .host_registry import (
    CLIENT_HOSTS as CLIENT_HOSTS,
)
from .host_registry import (
    ENTRY_HOSTS as ENTRY_HOSTS,
)
from .host_registry import (
    HOOK_CLIENT_HOSTS as HOOK_CLIENT_HOSTS,
)
from .host_registry import (
    READ_ONLY_CLIENT_HOSTS as READ_ONLY_CLIENT_HOSTS,
)

Origin = Literal[
    "human_direct",
    "assistant_visible",
    "tool_observation",
    "external_document",
    "host_generated",
    "memory_reinjection",
    "imported",
    "origin_unknown",
]
PrincipalKind = Literal["human", "assistant", "tool", "host", "document", "unknown"]
PrincipalResolution = Literal["verified", "unresolved"]
OriginalOrigin = Literal[
    "human_direct",
    "assistant_visible",
    "tool_observation",
    "external_document",
    "host_generated",
    "memory_reinjection",
    "origin_unknown",
]
DisplayOrder = Literal["observed", "unknown"]
StatementKind = Literal[
    "assertion",
    "decision",
    "request",
    "proposal",
    "hypothetical",
    "quotation",
    "fictional",
    "unknown",
]
Basis = Literal["direct_report", "observed", "derived_summary", "inferred_suggestion", "unknown"]
JsonValue = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


class Segment(TypedDict):
    group_key: str
    index: int
    total: int | None
    truncated: bool


class ArtifactVersionPayload(TypedDict):
    artifact_ref: str
    revision: int


class DisplaySnapshotPayload(TypedDict):
    order: DisplayOrder
    items: list[ArtifactVersionPayload]


SOURCE_CONTEXT_MAX_LEN = 64
SOURCE_CONTEXTS_MAX_ITEMS = 8
ENTRY_LABELS_MAX_ITEMS = 16


class SourceContext(TypedDict):
    platform: str
    chat_type: str


class EntryLabel(TypedDict):
    """Which agent a shared store's item came in through, as a reader is shown it."""

    id: str
    name: str


class SourcePrincipal(TypedDict):
    """Per-source principal metadata supplied by a trusted host boundary.

    ``principal_ref`` is an opaque installation-local authority key.  The
    optional ``display_name`` is presentation metadata only and must never be
    used to grant access or to manufacture an evidence quote.
    """

    kind: PrincipalKind
    resolution: PrincipalResolution
    principal_ref: NotRequired[str]
    display_name: NotRequired[str]


class SourceEvent(TypedDict):
    protocol_version: Literal["1.1"]
    source_event_key: str
    source_revision: int
    origin: Origin
    role: Literal["user", "assistant", "tool", "system", "document", "unknown"]
    content: str
    occurred_at: str | None
    native_occurred_at: NotRequired[str]
    recorded_at: str
    time_precision: Literal["instant", "day", "approximate", "unknown"]
    capture_state: Literal["complete", "partial", "gap"]
    evidence_refs: list[str]
    artifact_refs: NotRequired[list[str]]
    source_original_origin: NotRequired[OriginalOrigin]
    dataset_id: NotRequired[str]
    segment: NotRequired[Segment]
    display_snapshot: NotRequired[DisplaySnapshotPayload]
    source_context: NotRequired[SourceContext]
    source_principal: NotRequired[SourcePrincipal]


class RecallRequest(TypedDict):
    protocol_version: Literal["1.1"]
    request_id: str
    query: str
    mode: Literal["auto", "current", "history", "as_of", "method"]
    as_of: NotRequired[str]
    max_items: int
    budget_tokens: int
    focus_refs: NotRequired[list[str]]


class RecallItem(TypedDict):
    ref: str
    revision: int
    kind: Literal["event", "episode", "claim", "procedure", "artifact"]
    content: str
    temporal_status: Literal["current", "historical", "disputed", "unknown"]
    origin: str
    applicability: str
    evidence_refs: list[str]
    expandable: bool
    basis: Basis
    #: Qualification state of a derived claim, and the gate that decided it.
    #: Present only for claims. "proposed" means consolidation extracted it but
    #: qualification did not promote it: usable as a lead, never as settled
    #: fact. Without these the reader cannot tell the two apart.
    claim_state: NotRequired[Literal["proposed", "active", "superseded", "disputed", "retracted"]]
    qualification_reason: NotRequired[str]
    source_contexts: NotRequired[list[SourceContext]]
    #: When the item was said or observed: the source's occurrence time, or for
    #: a claim its newest evidence.  Without it a reader holding two answers to
    #: one question cannot tell which came later.
    occurred_at: NotRequired[str]
    #: In a shared store, the agents the item came in through: one for a source,
    #: every entry behind its evidence for a claim.  Another entry's memory is
    #: that agent's experience, not the reader's.  Absent in a local store.
    entries: NotRequired[list[EntryLabel]]


class RecallPacket(TypedDict):
    protocol_version: Literal["1.1"]
    request_id: str
    status: Literal["ok", "no_match", "partial", "unavailable"]
    memory_epoch: int | None
    items: list[RecallItem]
    gaps: list[str]
    diagnostic_ref: str | None
    answerability: Literal["supported", "partial", "ambiguous", "unknown"]
    coverage: Literal["complete_for_query", "partial", "unknown"]
    unmet_needs: list[str]


class EvidenceSpan(TypedDict):
    source_ref: str
    source_revision: int
    quote: str
    location: NotRequired[str]
    start: NotRequired[int]
    end: NotRequired[int]


class SupportedText(TypedDict):
    text: str
    evidence_refs: list[str]


class Procedure(TypedDict):
    conditions: list[str]
    non_applicable: list[str]
    method: list[str]
    verification_basis: Literal["user_accepted", "observed_once", "inferred_suggestion", "unknown"]
    counterexample_refs: list[str]


class Intention(TypedDict):
    cue: str
    target: str
    conditions: list[str]
    state: Literal["pending", "completed", "cancelled", "expired"]
    state_evidence_refs: list[str]


class Alias(TypedDict):
    name: str
    target_ref: str
    scope_description: str


EntityType = Literal["unknown", "person", "object", "place", "organization", "project"]
ENTITY_TYPES = frozenset(get_args(EntityType))


class ClaimProposal(TypedDict):
    importance: NotRequired[int]
    entity_type: NotRequired[EntityType]
    entity_names: NotRequired[list[str]]
    occurred_at: NotRequired[str | None]
    kind: Literal["fact", "preference", "constraint", "decision", "procedure", "intention", "alias", "observation"]
    subject: str
    predicate: str
    value_text: str
    conditions: list[str]
    statement_kind: StatementKind
    valid_from: str | None
    valid_to: str | None
    evidence_spans: list[EvidenceSpan]
    procedure: NotRequired[Procedure]
    intention: NotRequired[Intention]
    alias: NotRequired[Alias]


#: Kinds proved by something other than the value inside a quote.
VALUE_FREE_KINDS = frozenset({"procedure", "intention", "alias"})


class ResumeState(TypedDict):
    episode_ref: str | None
    goal: SupportedText
    decisions: list[SupportedText]
    verified_progress: list[SupportedText]
    open_items: list[SupportedText]
    blockers: list[SupportedText]
    next_step: str | None
    next_step_basis: Literal["user_requested", "existing_plan", "assistant_suggestion", "unknown"]
    artifact_refs: list[str]
    source_watermark: str
    evidence_refs: list[str]


class ReferenceBinding(TypedDict):
    mention: str
    candidate_refs: list[str]
    resolved_ref: str | None
    resolution: Literal["resolved", "ambiguous", "unresolved"]
    evidence_refs: list[str]


class ConsolidationResult(TypedDict):
    protocol_version: Literal["1.1"]
    source_refs: list[str]
    claim_proposals: list[ClaimProposal]
    resume_proposals: list[ResumeState]
    reference_proposals: list[ReferenceBinding]


class ContractError(ValueError):
    def __init__(self, code: str, field: str = "payload", hint: str | None = None) -> None:
        self.code = code
        self.field = field
        #: What the caller can do instead, where the refusal knows: a fixed sentence, never what was refused.
        self.hint = hint
        super().__init__(f"{code}: invalid {field}" if hint is None else f"{code}: invalid {field}: {hint}")


_SCHEMAS = frozenset(
    {
        "source_event",
        "recall_request",
        "recall_packet",
        "revise_request",
        "forget_request",
        "consolidation_result",
        "task_receipt",
        "profile_request",
        "entity_request",
        "profile_view",
        "entity_view",
        "trace_request",
        "trace_view",
        "memory_export_source",
        "memory_export_fact",
        "memory_export_fact_history",
        "memory_export_episode",
        "memory_export_manifest",
        "private_mode",
    }
)
_MODEL_REQUESTS = frozenset(
    {
        "recall_request",
        "revise_request",
        "forget_request",
        "profile_request",
        "entity_request",
        "trace_request",
    }
)
#: The instants a model writes into a request, rewritten to UTC before validation.
_MODEL_INSTANTS = {"recall_request": ("as_of",), "revise_request": ("valid_from",)}
_ORIGINS = frozenset(get_args(Origin))
MAX_PAYLOAD_BYTES = 2 * 1024 * 1024
MAX_DEPTH = 32
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+]00:00)\Z")


def bounded_source_context(value: object) -> SourceContext | None:
    """Accept only the exact optional platform/chat_type pair; never guess."""

    if type(value) is not dict or set(value) != {"platform", "chat_type"}:
        return None
    platform = value.get("platform")
    chat_type = value.get("chat_type")
    if type(platform) is not str or type(chat_type) is not str:
        return None
    platform = platform.strip()
    chat_type = chat_type.strip()
    if not 1 <= len(platform) <= SOURCE_CONTEXT_MAX_LEN:
        return None
    if not 1 <= len(chat_type) <= SOURCE_CONTEXT_MAX_LEN:
        return None
    return {"platform": platform, "chat_type": chat_type}


def bounded_source_contexts(value: object) -> list[SourceContext] | None:
    """De-duplicate visible source contexts; omit the field when none are known."""

    if type(value) is not list:
        return None
    collected: list[SourceContext] = []
    for item in value:
        context = bounded_source_context(item)
        if context is None or context in collected:
            continue
        collected.append(context)
        if len(collected) >= SOURCE_CONTEXTS_MAX_ITEMS:
            break
    return collected or None


def bounded_entry_labels(value: object) -> list[EntryLabel] | None:
    """Distinct entries, each exactly ``{id, name}``, ordered by id; omitted when none are known."""

    if type(value) is not list:
        return None
    collected: list[EntryLabel] = []
    for item in value:
        if type(item) is not dict or set(item) != {"id", "name"}:
            continue
        entry_id, name = item["id"], item["name"]
        if type(entry_id) is not str or not ENTRY_ID.fullmatch(entry_id):
            continue
        if type(name) is not str or not name.strip() or len(name) > 32:
            continue
        label: EntryLabel = {"id": entry_id, "name": name}
        if label in collected:
            continue
        collected.append(label)
        if len(collected) >= ENTRY_LABELS_MAX_ITEMS:
            break
    return sorted(collected, key=lambda label: label["id"]) or None


def _utc_time(value: object) -> bool:
    if not isinstance(value, str):
        return True
    if not _TIME.fullmatch(value):
        return False
    try:
        return datetime.fromisoformat(value).utcoffset() == timedelta(0)
    except ValueError:
        return False


#: RFC 3339 date-time with a numeric offset: local time, fraction, sign, hours, minutes.
_NUMERIC_OFFSET_TIME = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(\.\d+)?([+-])(\d{2}):(\d{2})", re.ASCII)


def utc_instant(value: object) -> object:
    """The same instant written in UTC, when a model used a non-zero offset.

    The contract accepts only ``Z``/``+00:00``, so a model writing
    ``2026-09-16T10:00:00+08:00`` would be refused although it names a correct
    instant; a model reads its memory's times in its host's zone and writes
    them back that way.  Bare dates, naive times, zero offsets and impossible
    dates or offsets are returned unchanged, so the validator still rejects
    them.
    """
    match = _NUMERIC_OFFSET_TIME.fullmatch(value) if type(value) is str else None
    if match is None:
        return value
    local, fraction, sign, hours, minutes = match.groups()
    offset = timedelta(hours=int(hours), minutes=int(minutes))
    if not offset or int(hours) > 23 or int(minutes) > 59:
        return value
    try:
        instant = datetime.fromisoformat(local) - (offset if sign == "+" else -offset)
    except (ValueError, OverflowError):
        return value
    return instant.isoformat(timespec="seconds") + (fraction or "") + "Z"


def utc_timestamp(value: object) -> str:
    """A timestamp with an explicit offset, as its UTC instant with microseconds; INPUT_INVALID for anything else."""
    if type(value) is not str:
        raise ContractError("INPUT_INVALID", "timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ContractError("INPUT_INVALID", "timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ContractError("INPUT_INVALID", "timestamp")
    return parsed.astimezone(UTC).isoformat(timespec="microseconds")


def _optional_timestamp(value: str | None) -> None:
    """Validate an optional trusted timestamp without changing its representation."""
    if value is not None:
        utc_timestamp(value)


def verified_human_principal_ref(principal: object) -> str | None:
    """The ref of a source principal that is a verified person; None for any other principal or none."""
    if not isinstance(principal, dict):
        return None
    if principal.get("kind") != "human" or principal.get("resolution") != "verified":
        return None
    value = principal.get("principal_ref")
    return value if isinstance(value, str) and value else None


def _json_tree(value: object, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        raise ContractError("INPUT_INVALID", "nesting")
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _json_tree(item, depth + 1)
        return
    if type(value) is dict and all(type(k) is str for k in value):
        for item in value.values():
            _json_tree(item, depth + 1)
        return
    raise ContractError("INPUT_INVALID", "json_value")


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise ContractError("INPUT_INVALID", "duplicate_key")
        result[key] = value
    return result


def decode_payload(value: str | bytes | dict) -> dict:
    try:
        if isinstance(value, (str, bytes)):
            raw = value.encode("utf-8") if isinstance(value, str) else value
            if len(raw) > MAX_PAYLOAD_BYTES:
                raise ContractError("INPUT_INVALID", "size")
            value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
        _json_tree(value)
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode("utf-8")) > MAX_PAYLOAD_BYTES or type(value) is not dict:
            raise ContractError("INPUT_INVALID", "size_or_root")
        return json.loads(encoded)
    except (UnicodeError, ValueError, TypeError, RecursionError) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError("INPUT_INVALID") from None


def _profile_view_items(payload: dict) -> list:
    sections = payload.get("sections") or {}
    items = []
    for name in ("facts", "preferences", "constraints", "decisions", "pending_intentions"):
        items.extend(sections.get(name) or [])
    items.extend(payload.get("disputed") or [])
    return items


def _validate_read_view_honesty(payload: dict, *, items: list) -> None:
    if items and payload.get("memory_epoch") is None:
        raise ContractError("INPUT_INVALID", "memory_epoch")
    if payload.get("scan_capped") and payload.get("coverage") == "complete_for_query":
        raise ContractError("INPUT_INVALID", "coverage")
    if payload.get("status") == "no_match" and payload.get("coverage") == "complete_for_query":
        raise ContractError("INPUT_INVALID", "coverage")


def _check_source_event(payload: dict) -> None:
    if (payload["occurred_at"] is None) != (payload["time_precision"] == "unknown"):
        raise ContractError("INPUT_INVALID", "time_precision")
    if payload["origin"] != "imported" and "source_original_origin" in payload:
        raise ContractError("INPUT_INVALID", "source_original_origin")
    if segment := payload.get("segment"):
        if segment["total"] is not None and segment["index"] >= segment["total"]:
            raise ContractError("INPUT_INVALID", "segment_index")
        if (segment["total"] is None or segment["truncated"]) and payload["capture_state"] == "complete":
            raise ContractError("INPUT_INVALID", "segment_completeness")
    if snapshot := payload.get("display_snapshot"):
        if not {item["artifact_ref"] for item in snapshot["items"]} <= set(payload.get("artifact_refs", [])):
            raise ContractError("INPUT_INVALID", "display_artifact_refs")


def _check_recall_packet(payload: dict) -> None:
    if payload["items"] and payload["memory_epoch"] is None:
        raise ContractError("INPUT_INVALID", "memory_epoch")


def _check_forget_request(payload: dict) -> None:
    if not set(payload["expected_revisions"]) <= set(payload["target_refs"]):
        raise ContractError("INPUT_INVALID", "expected_revisions")


def _check_consolidation_result(payload: dict, *, indexed_errors: bool = False) -> None:
    for index, claim in enumerate(payload["claim_proposals"]):
        _check_claim_contract(claim, index if indexed_errors else None)
    _check_reference_resolutions(payload, indexed_errors=indexed_errors)


def _check_claim_contract(claim: dict, index: int | None) -> None:
    # JSON Schema's integer includes 1.0. A source revision is serialized in
    # a versioned identity, where 1 and 1.0 name different references.
    for span_index, span in enumerate(claim["evidence_spans"]):
        if type(span["source_revision"]) is not int:
            field = (
                f"claim_proposals[{index}].evidence_spans[{span_index}].source_revision"
                if index is not None
                else "source_revision"
            )
            raise ContractError("INPUT_INVALID", field)
    start, end = claim["valid_from"], claim["valid_to"]
    if start is not None and end is not None and datetime.fromisoformat(end) <= datetime.fromisoformat(start):
        field = f"claim_proposals[{index}].valid_interval" if index is not None else "valid_interval"
        raise ContractError("DERIVATION_INVALID", field)


def _check_reference_resolutions(payload: dict, *, indexed_errors: bool) -> None:
    for index, binding in enumerate(payload["reference_proposals"]):
        if binding["resolution"] == "resolved" and binding["resolved_ref"] not in binding["candidate_refs"]:
            field = f"reference_proposals[{index}].resolved_ref" if indexed_errors else "resolved_ref"
            raise ContractError("DERIVATION_INVALID", field)
        if binding["resolution"] == "ambiguous" and len(binding["candidate_refs"]) < 2:
            field = f"reference_proposals[{index}].candidate_refs" if indexed_errors else "candidate_refs"
            raise ContractError("DERIVATION_INVALID", field)


#: Cross-field rules JSON Schema cannot express, keyed by schema name.
_CROSS_FIELD_CHECKS = {
    "source_event": _check_source_event,
    "recall_packet": _check_recall_packet,
    "profile_view": lambda payload: _validate_read_view_honesty(payload, items=_profile_view_items(payload)),
    "entity_view": lambda payload: _validate_read_view_honesty(payload, items=payload.get("statements") or []),
    "forget_request": _check_forget_request,
    "consolidation_result": _check_consolidation_result,
}


def _offending_field(error, *, indexed: bool = False) -> str:
    """The property a validation error is about, or the keyword when it is about the whole payload.

    The failing keyword alone does not say what to fix.  A recall asking for a
    day's memory with ``as_of`` written in a local offset would come back as
    ``INPUT_INVALID`` / ``format``, and an evaluation missing one property as
    ``required``: in both cases the name is already in the error, in its path or
    in the keyword's own value.  The same field is what a failed derivation
    feeds back to the model on its one repair attempt.
    """
    path = list(error.absolute_path)
    if indexed and any(type(part) is int for part in path):
        field = "".join(
            f"[{part}]" if type(part) is int else ("." if i else "") + str(part) for i, part in enumerate(path)
        )
        if error.validator == "required" and isinstance(error.instance, dict):
            missing = next((name for name in error.validator_value if name not in error.instance), None)
            if missing is not None:
                field += "." + missing
        return field
    named = [part for part in path if isinstance(part, str)]
    if named:
        return named[-1]
    if error.validator == "required" and isinstance(error.instance, dict):
        missing = [name for name in (error.validator_value or ()) if name not in error.instance]
        if missing:
            return missing[0]
    return str(error.validator or "schema")


@cache
def _schema_validator(name: str) -> Draft202012Validator:
    if name not in _SCHEMAS:
        raise ContractError("INPUT_INVALID", "schema_name")
    schema = json.loads((Path(__file__).parent / "contracts" / f"{name}.schema.json").read_text(encoding="utf-8"))
    checker = FormatChecker()
    checker.checks("date-time")(_utc_time)
    return Draft202012Validator(schema, format_checker=checker)


@cache
def claim_evidence_span_limit() -> int:
    """Return the stored claim's evidence capacity for locally assembled proposals."""
    schema = _schema_validator("consolidation_result").schema
    assert isinstance(schema, dict)
    claims = schema["properties"]["claim_proposals"]
    return claims["items"]["properties"]["evidence_spans"]["maxItems"]


def validate_payload(name: str, value: str | bytes | dict, *, indexed_errors: bool = False) -> dict:
    """Validate a payload; model repair may opt into indexed error paths."""
    validator = _schema_validator(name)
    payload = decode_payload(value)
    error = next(validator.iter_errors(payload), None)
    if error is not None:
        raise ContractError("INPUT_INVALID", _offending_field(error, indexed=indexed_errors))
    check = _CROSS_FIELD_CHECKS.get(name)
    if name == "consolidation_result":
        _check_consolidation_result(payload, indexed_errors=indexed_errors)
    elif check is not None:
        check(payload)
    return payload


def partition_consolidation_items(
    value: dict, *, align_claim: Callable[[dict, int], bool] | None = None
) -> dict[tuple[str, int], ContractError]:
    """Find malformed claim and resume items in a decoded model envelope.

    Envelope shape, array limits and reference proposals keep their strict
    contract. The aligner sees only schema-checked claims. Alignment may update
    transport-escaped fields, so their final shape is checked as well.
    """
    validator = _schema_validator("consolidation_result")
    schema = cast(dict, validator.schema)
    optional_items = ("claim_proposals", "resume_proposals")
    properties = {
        name: dict(spec, items=True) if name in optional_items else spec for name, spec in schema["properties"].items()
    }
    error = next(validator.evolve(schema=dict(schema, properties=properties)).iter_errors(value), None)
    if error is not None:
        raise ContractError("INPUT_INVALID", _offending_field(error, indexed=True))
    _check_reference_resolutions(value, indexed_errors=True)

    rejected = {}
    for collection in optional_items:
        item_schema = schema["properties"][collection]["items"]
        for index, item in enumerate(value[collection]):
            key = (collection, index)
            try:
                _validate_model_item(validator, item_schema, item, collection, index)
                if collection == "claim_proposals":
                    _check_claim_contract(item, index)
                    if align_claim is not None and _align_consolidation_claim(item, index, align_claim):
                        _validate_model_item(validator, item_schema, item, collection, index)
            except ContractError as exc:
                if exc.code not in {"INPUT_INVALID", "DERIVATION_INVALID"}:
                    raise
                rejected[key] = exc
    return rejected


_ORDINAL_UNITS = "个条点项步次"
_ENUMERATION_SUFFIX = re.compile(
    rf"[，,；;]\s*(?P<marker>第\s*[一二三四五六七八九十百\d]+\s*[{_ORDINAL_UNITS}]?"
    r"|\d+[.．、]|首先|其次|再次|另外|此外|最后)\s*$"
)


def _enumeration_continues_in_source(
    full_value: str, claim: dict, source_text: Mapping[tuple[str, int], str] | None
) -> bool:
    """Only strip a trailing ordinal/list marker when the cited source continues past that marker."""
    if not source_text:
        return True
    matched_any = False
    for span in claim.get("evidence_spans") or ():
        if not isinstance(span, dict):
            continue
        ref, rev = span.get("source_ref"), span.get("source_revision")
        if not isinstance(ref, str) or type(rev) is not int:
            continue
        content = source_text.get((ref, rev))
        if not content or full_value not in content:
            continue
        matched_any = True
        start = 0
        while (pos := content.find(full_value, start)) >= 0:
            tail = content[pos + len(full_value) :].lstrip(" \t")
            if tail and tail[0] not in "。！？!?.\n":
                return True
            start = pos + len(full_value)
    return not matched_any


def clean_claim_enumeration_suffix(claim: dict, source_text: Mapping[tuple[str, int], str] | None = None) -> bool:
    """Strip a trailing list-enumeration marker from ``value_text`` and tighten matching span quotes."""
    value = claim.get("value_text")
    if type(value) is not str:
        return False
    suffix = _ENUMERATION_SUFFIX.search(value)
    if suffix is None or not (trimmed := value[: suffix.start()].rstrip()):
        return False
    if not _enumeration_continues_in_source(value, claim, source_text):
        return False
    claim["value_text"] = trimmed
    marker = nfkc_letters_and_digits(suffix["marker"])
    _tighten_enumeration_quotes(claim, marker, source_text=source_text)
    return True


def _align_consolidation_claim(claim: dict, index: int, align_claim: Callable[[dict, int], bool]) -> bool:
    """Clean an enumeration tail before a model judgement binds this claim."""
    value = claim["value_text"]
    suffix = _ENUMERATION_SUFFIX.search(value)
    available = (getattr(align_claim, "keywords", None) or {}).get("available")
    source_text = (
        {key: src.event["content"] for key, src in available.items() if hasattr(src, "event")}
        if isinstance(available, Mapping)
        else None
    )
    if (
        suffix is None
        or not (trimmed := value[: suffix.start()].rstrip())
        or not _enumeration_continues_in_source(value, claim, source_text)
    ):
        return align_claim(claim, index)
    claim["value_text"] = trimmed
    marker = nfkc_letters_and_digits(suffix["marker"])
    # Prefer the full quote to locate the right occurrence when its shorter
    # prefix repeats. If only the prefix is real, it still has to pass alignment.
    try:
        align_claim(claim, index)
    except ContractError as exc:
        if not exc.field.endswith(".quote") or not _tighten_enumeration_quotes(claim, marker):
            raise
        align_claim(claim, index)
    else:
        _tighten_enumeration_quotes(claim, marker)
    return True


def _tighten_enumeration_quotes(
    claim: dict, marker: str, *, source_text: Mapping[tuple[str, int], str] | None = None
) -> bool:
    """Keep the prefix of matching quotes and move their half-open end with it."""
    changed = False
    for span in claim.get("evidence_spans") or ():
        if not isinstance(span, dict) or type(span.get("quote")) is not str:
            continue
        quote = span["quote"]
        suffix = _ENUMERATION_SUFFIX.search(quote)
        if suffix is None or nfkc_letters_and_digits(suffix["marker"]) != marker:
            continue
        trimmed = quote[: suffix.start()].rstrip()
        if not nfkc_letters_and_digits(trimmed):
            continue
        if source_text is not None:
            ref, rev = span.get("source_ref"), span.get("source_revision")
            if isinstance(ref, str) and type(rev) is int:
                content = source_text.get((ref, rev))
                if content is not None and trimmed not in content:
                    continue
        span["quote"] = trimmed
        if "end" in span:
            span["end"] -= len(quote) - len(trimmed)
        changed = True
    return changed


def _validate_model_item(validator, schema, item, collection, index) -> None:
    error = next(validator.descend(item, schema, path=index), None)
    if error is not None:
        error.path.appendleft(collection)
        raise ContractError("INPUT_INVALID", _offending_field(error, indexed=True))


@dataclass(frozen=True)
class ArtifactVersion:
    artifact_ref: str
    revision: int

    def __post_init__(self) -> None:
        if type(self.artifact_ref) is not str or not self.artifact_ref.strip() or len(self.artifact_ref) > 240:
            raise ContractError("INPUT_INVALID", "artifact_ref")
        if type(self.revision) is not int or self.revision < 1:
            raise ContractError("INPUT_INVALID", "artifact_revision")


@dataclass(frozen=True)
class DisplaySnapshot:
    order: DisplayOrder
    items: tuple[ArtifactVersion, ...]

    def __post_init__(self) -> None:
        if self.order not in get_args(DisplayOrder) or type(self.items) is not tuple or len(self.items) > 32:
            raise ContractError("INPUT_INVALID", "display_snapshot")
        if any(not isinstance(item, ArtifactVersion) for item in self.items):
            raise ContractError("INPUT_INVALID", "display_snapshot")

    def to_payload(self) -> DisplaySnapshotPayload:
        return {
            "order": self.order,
            "items": [{"artifact_ref": item.artifact_ref, "revision": item.revision} for item in self.items],
        }


#: ``local`` is one host's own store, bound to its directory and exact scope set.
#: ``shared`` is one store several entries attach to: its identity is a fixed id
#: that survives a move, and each entry binds a subset of its scopes.
INSTALLATION_KINDS = frozenset({"local", "shared"})
#: An entry names the agent a source came in through.  Operator-assigned, never
#: model-supplied; ``local`` is what every row of a store that predates entries carries.
ENTRY_ID = re.compile(r"[a-z][a-z0-9-]{1,31}")

#: What one local binding can carry.
MAX_BINDING_SCOPES = 128
#: What one shared binding can carry.  A shared store's worker binds every scope
#: the store holds, and each entry brings its own: three entries of one store
#: have 221 distinct scopes between them, five 369.  Attaching an entry is
#: refused before the store would pass this.
MAX_SHARED_SCOPES = 1024


@dataclass(frozen=True)
class InstanceBinding:
    agent_id: str
    installation_id: str
    data_directory: Path
    scope_ids: frozenset[str]
    test_mode: bool = False
    installation_kind: str = "local"

    def __post_init__(self) -> None:
        for value in (self.agent_id, self.installation_id):
            if type(value) is not str or not value.strip() or len(value) > 240:
                raise ContractError("IDENTITY_UNBOUND")
        if not isinstance(self.data_directory, Path) or not self.data_directory.is_absolute():
            raise ContractError("IDENTITY_UNBOUND", "data_directory")
        if type(self.installation_kind) is not str or self.installation_kind not in INSTALLATION_KINDS:
            raise ContractError("IDENTITY_UNBOUND", "installation_kind")
        limit = MAX_SHARED_SCOPES if self.installation_kind == "shared" else MAX_BINDING_SCOPES
        if type(self.scope_ids) is not frozenset or not self.scope_ids or len(self.scope_ids) > limit:
            raise ContractError("IDENTITY_UNBOUND", "scope_ids")
        if any(type(s) is not str or not s.strip() or len(s) > 240 for s in self.scope_ids):
            raise ContractError("IDENTITY_UNBOUND", "scope_ids")
        if type(self.test_mode) is not bool:
            raise ContractError("IDENTITY_UNBOUND", "test_mode")


@dataclass(frozen=True)
class ImportProvenance:
    """Runtime attestation from an authorized importer, never a model field.

    The importer verifies the manifest and its source records before constructing
    this value. A role label or source_original_origin in raw input is insufficient.
    """

    original_origin: OriginalOrigin
    manifest_sha256: str
    source_fingerprints: frozenset[str]

    def __post_init__(self) -> None:
        if (
            self.original_origin not in get_args(OriginalOrigin)
            or type(self.manifest_sha256) is not str
            or not re.fullmatch(r"[0-9a-f]{64}", self.manifest_sha256)
            or type(self.source_fingerprints) is not frozenset
            or not 1 <= len(self.source_fingerprints) <= 200
            or any(type(s) is not str or not re.fullmatch(r"[0-9a-f]{64}", s) for s in self.source_fingerprints)
        ):
            raise ContractError("IDENTITY_UNBOUND", "import_provenance")


@dataclass(frozen=True)
class TrustedSourcePrincipal:
    """Host-attested source actor, kept separate from model-visible text."""

    kind: PrincipalKind
    resolution: PrincipalResolution
    principal_ref: str | None = None
    display_name: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in get_args(PrincipalKind) or self.resolution not in get_args(PrincipalResolution):
            raise ContractError("IDENTITY_UNBOUND", "source_principal")
        if self.resolution == "verified":
            if type(self.principal_ref) is not str or not self.principal_ref.strip() or len(self.principal_ref) > 240:
                raise ContractError("IDENTITY_UNBOUND", "source_principal")
        elif self.principal_ref is not None:
            raise ContractError("IDENTITY_UNBOUND", "source_principal")
        if self.display_name is not None and (
            type(self.display_name) is not str or not self.display_name.strip() or len(self.display_name) > 120
        ):
            raise ContractError("IDENTITY_UNBOUND", "source_principal")

    def to_payload(self) -> SourcePrincipal:
        payload: SourcePrincipal = {"kind": self.kind, "resolution": self.resolution}
        if self.principal_ref is not None:
            payload["principal_ref"] = self.principal_ref
        if self.display_name is not None:
            payload["display_name"] = self.display_name
        return payload


def import_source_fingerprint(event: SourceEvent) -> str:
    """Bind attestation to exact source identity, origin, time and content.

    A later transport receipt timestamp is not a new source version.
    """
    value = validate_payload("source_event", cast(dict[str, JsonValue], event))
    body = {k: v for k, v in value.items() if k != "recorded_at"}
    return hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _validate_compaction(sequence: int | None, epoch: str | None) -> None:
    """Validate a host-owned counter together with its client generation."""
    if sequence is not None and (type(sequence) is not int or not 1 <= sequence < 2**63):
        raise ContractError("IDENTITY_UNBOUND", "compaction_seq")
    if epoch is not None and (type(epoch) is not str or not 1 <= len(epoch) <= 64):
        raise ContractError("IDENTITY_UNBOUND", "compaction_epoch")
    if (sequence is None) != (epoch is None):
        raise ContractError("IDENTITY_UNBOUND", "compaction_pair")


@dataclass(frozen=True)
class RequestMessageBinding:
    """Runtime witness of one native request's latest complete user occurrence.

    Adapters create this after capture, outside model arguments. The liveness
    callback revokes a witness when execution ends or a newer request starts.
    It conveys no scope grant and is never serialized into stored sources.
    """

    binding: InstanceBinding
    entry_id: str | None
    session_id: str
    project_id: str | None
    branch_id: str | None
    scope_id: str
    source_ref: str
    source_revision: int
    content_sha256: str
    occurrence: str
    human_principal: TrustedSourcePrincipal
    live: Callable[[], bool] = dataclass_field(compare=False, repr=False)

    def validate(self, context, source) -> None:
        """Require the same live request, verified speaker and unfiltered source."""
        principal = self.human_principal
        if (
            not self.live()
            or (self.binding, self.entry_id, self.session_id, self.project_id, self.branch_id)
            != (context.binding, context.entry_id, context.session_id, context.project_id, context.branch_id)
            or self.scope_id not in context.allowed_scope_ids
            or principal is None
            or verified_human_principal_ref(principal.to_payload()) is None
            or context.actor_origin not in {"human_direct", "assistant_visible"}
            or (context.actor_origin == "human_direct" and context.source_principal != principal)
            or source is None
            or (source.ref, source.revision, source.scope_id, source.session_id, source.project_id, source.branch_id)
            != (self.source_ref, self.source_revision, self.scope_id, self.session_id, self.project_id, self.branch_id)
            or source.entry_id != (context.entry_id or "local")
            or source.project_root != context.project_root
            or source.project_identity != "local"
            or context.project_identity != "local"
            or source.event.get("source_principal") != principal.to_payload()
            or source.event["origin"] != "human_direct"
            or source.event["role"] != "user"
            or source.event["capture_state"] != "complete"
            or source.capture_gaps
            or source.suppressed
            or hashlib.sha256(source.event["content"].encode("utf-8")).hexdigest() != self.content_sha256
        ):
            raise ContractError("ACCESS_DENIED", "request_message_binding")


@dataclass(frozen=True)
class TrustedContext:
    """Host-attested request identity and scope grants, with runtime proofs kept outside model payloads."""

    binding: InstanceBinding
    session_id: str
    allowed_scope_ids: frozenset[str]
    actor_origin: Origin
    project_id: str | None = None
    branch_id: str | None = None
    recent_messages: tuple[str, ...] = ()
    display_snapshot: DisplaySnapshot | None = None
    import_provenance: ImportProvenance | None = None
    task_anchor: str | None = None
    environment_revision: str | None = None
    source_principal: TrustedSourcePrincipal | None = None
    #: The entry this context speaks for, filled by an adapter from its attachment
    #: pointer.  ``None`` outside a shared store, and for the shared worker.
    entry_id: str | None = None
    #: The normalized working directory a host supplied for this context, when it
    #: has one.  It lets a project-scoped private interval match without treating
    #: a project id or a conversation title as a filesystem path.
    project_root: str | None = None
    #: Remote directories were resolved on their owner; an unverifiable identity
    #: remains explicit across retries instead of being resolved on another machine.
    project_identity: Literal["local", "remote", "unverified"] = "local"
    #: A host-owned compaction watermark for this session, never a scope grant.
    compacted_at: str | None = None
    compaction_seq: int | None = None
    compaction_epoch: str | None = None
    #: Host-owned entry-owner binding. A None principal asks for the reader's
    #: entry owner; a source principal must be checked against that entry's grants.
    #: The final argument is a memo owned by one pairing request, never by this context.
    #: Runtime-only, never serialized or accepted from a capture/query payload.
    owner_resolver: Callable[[str, SourcePrincipal | None, dict], str | None] | None = dataclass_field(
        default=None, compare=False, repr=False
    )
    #: Read-view subjects approved as the same owner, with the queried principal first.
    #: None asks for the approved capture owner only when a local stdio entry explicitly enables it.
    #: This runtime-only proof identifies subjects and never grants scopes or mutation authority.
    subject_resolver: Callable[[str | None], tuple[str, ...]] | None = dataclass_field(
        default=None, compare=False, repr=False
    )
    request_message: RequestMessageBinding | None = dataclass_field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.binding, InstanceBinding):
            raise ContractError("IDENTITY_UNBOUND")
        if (self.owner_resolver is not None and not callable(self.owner_resolver)) or (
            self.subject_resolver is not None and not callable(self.subject_resolver)
        ):
            field = (
                "owner_resolver"
                if self.owner_resolver is not None and not callable(self.owner_resolver)
                else "subject_resolver"
            )
            raise ContractError("IDENTITY_UNBOUND", field)
        if self.entry_id is not None and (type(self.entry_id) is not str or not ENTRY_ID.fullmatch(self.entry_id)):
            raise ContractError("IDENTITY_UNBOUND", "entry_id")
        if type(self.session_id) is not str or not self.session_id.strip() or len(self.session_id) > 240:
            raise ContractError("IDENTITY_UNBOUND", "session_id")
        if type(self.allowed_scope_ids) is not frozenset or not self.allowed_scope_ids <= self.binding.scope_ids:
            raise ContractError("ACCESS_DENIED")
        if type(self.actor_origin) is not str or self.actor_origin not in _ORIGINS:
            raise ContractError("IDENTITY_UNBOUND", "actor_origin")
        for key in (self.project_id, self.branch_id, self.task_anchor, self.environment_revision):
            if key is not None and (type(key) is not str or not key.strip() or len(key) > 240):
                raise ContractError("IDENTITY_UNBOUND", "context_key")
        if self.project_root is not None and (
            type(self.project_root) is not str or not self.project_root.strip() or len(self.project_root) > 1024
        ):
            raise ContractError("IDENTITY_UNBOUND", "project_root")
        if self.project_identity not in ("local", "remote", "unverified"):
            raise ContractError("IDENTITY_UNBOUND", "project_identity")
        _optional_timestamp(self.compacted_at)
        _validate_compaction(self.compaction_seq, self.compaction_epoch)
        if (
            type(self.recent_messages) is not tuple
            or len(self.recent_messages) > 8
            or any(type(x) is not str or len(x) > 8192 for x in self.recent_messages)
        ):
            raise ContractError("INPUT_INVALID", "context_budget")
        if self.display_snapshot is not None and not isinstance(self.display_snapshot, DisplaySnapshot):
            raise ContractError("INPUT_INVALID", "display_snapshot")
        if self.import_provenance is not None and (
            self.actor_origin != "imported" or not isinstance(self.import_provenance, ImportProvenance)
        ):
            raise ContractError("IDENTITY_UNBOUND", "import_provenance")
        invalid_request = self.request_message is not None and not isinstance(
            self.request_message, RequestMessageBinding
        )
        if invalid_request or (
            self.source_principal is not None and not isinstance(self.source_principal, TrustedSourcePrincipal)
        ):
            raise ContractError(
                "IDENTITY_UNBOUND", "request_message_binding" if invalid_request else "source_principal"
            )


def validate_model_request(name: str, value: str | bytes | dict, context: TrustedContext) -> dict:
    if name not in _MODEL_REQUESTS:
        raise ContractError("ACCESS_DENIED")
    if not isinstance(context, TrustedContext) or not context.allowed_scope_ids:
        raise ContractError("ACCESS_DENIED")
    payload = decode_payload(value)
    for key in _MODEL_INSTANTS.get(name, ()):
        if key in payload:
            payload[key] = utc_instant(payload[key])
    return validate_payload(name, payload)


def validate_capture(value: str | bytes | dict, context: TrustedContext) -> SourceEvent:
    if not isinstance(context, TrustedContext) or not context.allowed_scope_ids:
        raise ContractError("ACCESS_DENIED")
    event = validate_payload("source_event", value)
    if event["origin"] != context.actor_origin:
        raise ContractError("ACCESS_DENIED", "origin")
    trusted_principal = context.source_principal.to_payload() if context.source_principal is not None else None
    supplied_principal = event.get("source_principal")
    if supplied_principal is not None and supplied_principal != trusted_principal:
        raise ContractError("ACCESS_DENIED", "source_principal")
    if trusted_principal is not None:
        event["source_principal"] = trusted_principal
    if "dataset_id" in event and not context.binding.test_mode:
        raise ContractError("ACCESS_DENIED", "dataset_id")
    snapshot = event.get("display_snapshot")
    if snapshot and snapshot["order"] == "observed":
        if context.display_snapshot is None or snapshot != context.display_snapshot.to_payload():
            raise ContractError("ACCESS_DENIED", "display_snapshot")
    return cast(SourceEvent, event)


@dataclass(frozen=True)
class SourceSnapshot:
    ref: str
    revision: int
    content: str
    scope_id: str
    origin: Origin
    read_blocked: bool = False
    verified_original_origin: OriginalOrigin | None = None

    def __post_init__(self) -> None:
        if any(type(value) is not str or not value.strip() or len(value) > 240 for value in (self.ref, self.scope_id)):
            raise ContractError("INPUT_INVALID", "source_identity")
        if type(self.revision) is not int or self.revision < 1 or type(self.read_blocked) is not bool:
            raise ContractError("INPUT_INVALID", "source_revision")
        if type(self.content) is not str or type(self.origin) is not str or self.origin not in _ORIGINS:
            raise ContractError("INPUT_INVALID", "source_snapshot")
        if self.verified_original_origin is not None and (
            self.origin != "imported" or self.verified_original_origin not in get_args(OriginalOrigin)
        ):
            raise ContractError("INPUT_INVALID", "verified_original_origin")


def nfkc_letters_and_digits(value: object) -> str:
    """Comparable letters and digits, ignoring case, width, spacing and punctuation."""
    text = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return "".join(character for character in text if character.isalnum())


def proposal_normalized_value_in_evidence(proposal: Mapping, contents: Iterable[str]) -> bool:
    """Check normalized whole-value containment for kinds grounded by their value."""
    value = nfkc_letters_and_digits(proposal.get("value_text"))
    if proposal.get("kind") in VALUE_FREE_KINDS or not value:
        return True
    return any(value in nfkc_letters_and_digits(content) for content in contents)


# Chinese enumeration indices are ordinals, so “第9项” does not supply the
# standalone number “9”. Keep dotted and hyphenated identifiers whole as well.
_LITERAL_TOKEN = re.compile(rf"第\s*\d+\s*[{_ORDINAL_UNITS}]|[A-Za-zＡ-Ｚａ-ｚ_\d]+(?:[.-][A-Za-zＡ-Ｚａ-ｚ_\d]+)*")
_CALENDAR_DATE = re.compile(r"\d{4}([.-])(?:0[1-9]|1[0-2])\1(?:0[1-9]|[12]\d|3[01])")
_LABEL_VERSION = re.compile(r"[vV]\d+")
_IPV6_CANDIDATE = re.compile(
    r"(?<![A-Za-z0-9_.:-])(?:[0-9A-Fa-f]{0,4}:){2,7}[0-9A-Fa-f]{0,4}(?:\.\d{1,3}){0,3}(?![A-Za-z0-9_.:-])"
)
_HOST_PORT = re.compile(
    r"(?<![A-Za-z0-9_.:-])(?:\[[0-9A-Fa-f:]+\]|[A-Za-z0-9_]+(?:\.[A-Za-z0-9_-]+)+):\d{2,5}(?![A-Za-z0-9_.:-])"
)
_DNS_LABEL = re.compile(r"(?<![A-Za-z0-9_.-])[A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z][A-Za-z0-9_-]*)+(?![A-Za-z0-9_.-])")


def _hard_literals(text: str) -> set[str]:
    # Preserve calendar-date separator equivalence while keeping versions, IPv4/IPv6,
    # host:port endpoints, and dotted hostnames/domains anchored as complete tokens.
    normalized = unicodedata.normalize("NFKC", text)
    ipv6_spans: list[tuple[int, int]] = []
    tokens: set[str] = set()
    for match in _IPV6_CANDIDATE.finditer(normalized):
        try:
            tokens.add(f"ipv6:{ip_address(match.group(0))}")
            ipv6_spans.append(match.span())
        except ValueError:
            continue
    for match in _HOST_PORT.finditer(normalized):
        tokens.add(f"ep:{match.group(0).casefold()}")
    for match in _DNS_LABEL.finditer(normalized):
        tokens.add(f"dns:{match.group(0).casefold()}")
    masked = list(normalized)
    for start, end in ipv6_spans:
        masked[start:end] = [" "] * (end - start)
    for token in _LITERAL_TOKEN.findall("".join(masked)):
        if token.startswith("第") or not any(char.isdecimal() for char in token):
            continue
        tokens.add(token.replace(".", "-") if _CALENDAR_DATE.fullmatch(token) else token)
    return tokens


def proposal_value_in_evidence(proposal: Mapping, contents: Iterable[str], *, require_full_value: bool = True) -> bool:
    """Require exact hard literals in cited sources and optionally the normalized whole value.

    Positioned proposals can qualify paraphrases separately. Hard literals still
    need full tokens in cited sources, with identifier spelling preserved.
    """
    cited = tuple(contents)
    value = str(proposal.get("value_text") or "")
    needed = _hard_literals(value)
    missing = set(needed)
    label = nfkc_letters_and_digits(value) if any(_LABEL_VERSION.fullmatch(token) for token in missing) else ""
    per_source: list[set[str]] = []
    for content in cited:
        literals = _hard_literals(content)
        per_source.append(literals)
        missing.difference_update(literals)
        if label and missing:
            # A spaced label such as “model v4 flash” can cite a hyphenated
            # spelling of the same whole label. Its version still matches raw.
            for literal in literals:
                if nfkc_letters_and_digits(literal) == label:
                    missing.difference_update(part for part in literal.split("-") if _LABEL_VERSION.fullmatch(part))
    if missing:
        return False
    # A compact single-token endpoint/identifier cannot be stitched together out of separate sources.
    if len(needed) > 1 and len(cited) > 1 and not re.search(r"[\s,，;；、]", value.strip()):
        if not any(needed <= literals for literals in per_source):
            return False
    return not require_full_value or proposal_normalized_value_in_evidence(proposal, cited)


def _validate_claim_evidence(
    claim: Mapping,
    declared: set[str],
    available: Mapping[str, SourceSnapshot],
) -> None:
    """Validate a claim against declared, accessible sources without inferring a value.

    The caller has already validated payload shape and that every declared
    reference is available. Only the claim's cited sources may support its value.
    """
    cited_contents = []
    for span in claim["evidence_spans"]:
        key = f"{span['source_ref']}@{span['source_revision']}"
        # Two findings, each with its own name: under one, every rejection would
        # read ``evidence_span`` whether the model cited a source it never
        # declared or quoted one it had. Only the second is about the words
        # it wrote, and only the second is what the quote ladder can repair.
        if key not in declared:
            raise ContractError("DERIVATION_INVALID", "evidence_undeclared_source")
        if span["quote"] not in available[key].content:
            raise ContractError("DERIVATION_INVALID", "evidence_quote")
        cited_contents.append(available[key].content)
    validate_evidence_positions(claim, {(s.ref, s.revision): s.content for s in available.values()})
    if not proposal_value_in_evidence(claim, cited_contents, require_full_value=not positioned_evidence(claim)):
        raise ContractError("DERIVATION_INVALID", "evidence_value")
    for ref in claim.get("procedure", {}).get("counterexample_refs", []):
        if ref not in declared:
            raise ContractError("SOURCE_MISSING")
    for ref in claim.get("intention", {}).get("state_evidence_refs", []):
        if ref not in declared:
            raise ContractError("SOURCE_MISSING")


def _grounded_claims(
    claims: list,
    declared: set[str],
    available: Mapping[str, SourceSnapshot],
    ungrounded_values: list[int] | None,
) -> list:
    """Each claim checked against the sources it cites; with ``ungrounded_values``, a claim whose value none of them
    carries is left out and its index recorded there instead of refusing the whole proposal."""
    kept = []
    for index, claim in enumerate(claims):
        try:
            _validate_claim_evidence(claim, declared, available)
        except ContractError as exc:
            # Refused whole, one such claim would cost a worker every other claim, summary and reference the result
            # held (2.0% of one store's results in a week, 119 claims with them); stored, it could never be
            # promoted (``core/evidence_question.unanswerable_reason``).
            if ungrounded_values is None or exc.field != "evidence_value":
                raise
            ungrounded_values.append(index)
            continue
        kept.append(claim)
    return kept


def validate_proposal_references(
    value: str | bytes | dict,
    sources: tuple[SourceSnapshot, ...],
    context: TrustedContext,
    *,
    ungrounded_values: list[int] | None = None,
) -> ConsolidationResult:
    """``ungrounded_values``, when given, receives the index of each claim whose value no cited source carries,
    and the claim is left out of the result instead of refusing it: a worker's result keeps everything else it
    proposed.  Without it such a claim refuses the whole proposal, as a host's proposal must be."""
    if not isinstance(context, TrustedContext) or not context.allowed_scope_ids:
        raise ContractError("ACCESS_DENIED")
    result = validate_payload("consolidation_result", value)
    available: dict[str, SourceSnapshot] = {}
    for source in sources:
        if source.scope_id in context.allowed_scope_ids and not source.read_blocked:
            key = f"{source.ref}@{source.revision}"
            if key in available:
                raise ContractError("DERIVATION_INVALID", "duplicate_source")
            available[key] = source
    declared = set(result["source_refs"])
    if not declared <= available.keys():
        raise ContractError("SOURCE_MISSING")
    result["claim_proposals"] = _grounded_claims(result["claim_proposals"], declared, available, ungrounded_values)
    for resume in result["resume_proposals"]:
        refs = list(resume["evidence_refs"]) + resume["goal"]["evidence_refs"]
        for field in ("decisions", "verified_progress", "open_items", "blockers"):
            for item in resume[field]:
                refs.extend(item["evidence_refs"])
        if not set(refs) <= declared:
            raise ContractError("SOURCE_MISSING")
        for item in resume["verified_progress"]:
            if not any(
                (available[ref].verified_original_origin or available[ref].origin)
                in {"human_direct", "tool_observation"}
                for ref in item["evidence_refs"]
            ):
                raise ContractError("DERIVATION_INVALID", "verified_progress_origin")
    for binding in result["reference_proposals"]:
        if not set(binding["evidence_refs"]) <= declared:
            raise ContractError("SOURCE_MISSING")
    return cast(ConsolidationResult, result)


def positioned_evidence(proposal) -> bool:
    """Whether every evidence span carries a complete Unicode half-open interval."""
    spans = proposal.get("evidence_spans") or ()
    return bool(spans) and all("start" in span and "end" in span for span in spans)


def validate_evidence_positions(proposal, contents) -> None:
    """Reject invented, partial or mismatched offsets before a model can see them."""
    for span in proposal["evidence_spans"]:
        if "start" not in span and "end" not in span:
            continue
        start, end = span.get("start"), span.get("end")
        content = contents.get((span["source_ref"], span["source_revision"]))
        if (
            type(start) is not int
            or type(end) is not int
            or content is None
            or not 0 <= start < end <= len(content)
            or content[start:end] != span["quote"]
        ):
            raise ContractError("DERIVATION_INVALID", "evidence_position")
