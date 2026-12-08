"""Content-free metadata for remote hook envelopes and their durable spool copies.

The transport and backup reader share the wire translation. Privacy decisions
and clock uncertainty belong to Core; this module never opens a store or sends.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any


def stored_session_id(session_id: str, *, entry_id: str | None = None) -> str:
    """Translate a client session to its entry's stored identity; local sessions keep their key."""
    return f"{entry_id}:{session_id}" if entry_id is not None else session_id


def _payload(body):
    """Bare transcript records carry no hook payload or routing identity."""
    value = body.get("payload")
    return value if isinstance(value, dict) else {}


def _record_clocks(body):
    """Yield each record's timestamp and its own calibration, including native records."""
    record = body.get("record")
    if isinstance(record, dict):
        for item in record.get("lines") or ():
            if isinstance(item, list) and len(item) == 2 and isinstance(item[1], dict):
                yield item[1].get("occurred_at"), item[1].get("clock")
    native = _payload(body).get("record")
    for row in native if isinstance(native, list) else ():
        if not isinstance(row, dict):
            continue
        value = row.get("time")
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            continue
        try:
            moment = datetime.fromtimestamp(value / 1000, UTC).isoformat().replace("+00:00", "Z")
        except (OverflowError, ValueError, OSError):
            continue
        yield moment, row.get("clock")


def prompt_times(body: dict[str, Any], observed_at: str | None, host: str | None = None) -> list[str | None]:
    """Check a replayed native input at its own time as well as at hook receipt."""
    moments: list[str | None] = [observed_at] if isinstance(observed_at, str) else []
    payload = _payload(body)
    if host == "antigravity" and payload.get("hook_event_name") == "UserPromptSubmit" and payload.get("prompt"):
        original = payload.get("occurred_at")
        # None is an unknown event time. Core evaluates it against private history.
        moments.append(original if isinstance(original, str) else None)
    return moments


def event_times(body: dict[str, Any], observed_at: str | None, host: str | None = None) -> list:
    """Distinct event timestamps without copying any message body."""
    payload = _payload(body)
    if payload.get("hook_event_name") == "PrivateCheck":
        return payload.get("times") or []
    moments = prompt_times(body, observed_at, host)
    moments.extend(moment for moment, _clock in _record_clocks(body) if isinstance(moment, str))
    return list(dict.fromkeys(moments))


_FRESH_PROMPT_CLOCK_WINDOW_SECONDS = 60.0
_FRESH_RECORD_CLOCK_WINDOW_SECONDS = 300.0


def _parse_utc(value: object) -> datetime | None:
    if type(value) is not str:
        return None
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        return None
    return moment.astimezone(UTC)


def _valid_clock_anchor(clock: object) -> datetime | None:
    """Return the calibration client_at timestamp when clock carries a complete round-trip triple."""
    if not isinstance(clock, dict):
        return None
    sent = _parse_utc(clock.get("client_at"))
    server = _parse_utc(clock.get("server_at"))
    received = _parse_utc(clock.get("received_at"))
    if sent is None or server is None or received is None or received < sent:
        return None
    return sent


def _fresh_clock_for(
    moment: object, body: dict[str, Any], envelope_clock: dict[str, Any] | None, max_delta: float
) -> dict[str, Any] | None:
    """Allow freshly observed live turn timestamps within max_delta of calibration to inherit envelope_clock."""
    if body.get("fresh_observation") is not True:
        return None
    anchor = _valid_clock_anchor(envelope_clock)
    parsed = _parse_utc(moment)
    if anchor is None or parsed is None:
        return None
    if abs((anchor - parsed).total_seconds()) > max_delta:
        return None
    return envelope_clock


def private_metadata(body: dict[str, Any], times: list | None = None, *, host: str | None = None) -> dict[str, Any]:
    """Bind each event to its original clock; ambiguous duplicates stay uncalibrated."""
    payload = _payload(body)
    moments = event_times(body, body.get("observed_at"), host) if times is None else times
    envelope_clock = body.get("clock") if isinstance(body.get("clock"), dict) else None
    clocks: dict[Any, Any] = {body.get("observed_at"): envelope_clock}

    def remember(moment, clock):
        if moment is None:
            return
        clocks[moment] = clock if moment not in clocks or clocks[moment] == clock else None

    if payload.get("hook_event_name") == "PrivateCheck":
        supplied = payload.get("clocks") or [None] * len(payload.get("times") or [])
        for moment, clock in zip(payload.get("times") or [], supplied, strict=True):
            remember(moment, envelope_clock if payload.get("fresh_observation") is True else clock)
    if (
        host == "antigravity"
        and payload.get("hook_event_name") == "UserPromptSubmit"
        and payload.get("prompt")
        and isinstance(payload.get("occurred_at"), str)
    ):
        remember(
            payload["occurred_at"],
            _fresh_clock_for(payload["occurred_at"], body, envelope_clock, _FRESH_PROMPT_CLOCK_WINDOW_SECONDS),
        )
    for moment, clock in _record_clocks(body):
        resolved = (
            clock
            if isinstance(clock, dict)
            else _fresh_clock_for(moment, body, envelope_clock, _FRESH_RECORD_CLOCK_WINDOW_SECONDS)
        )
        remember(moment, resolved)
    return dict(
        session_id=payload.get("session_id"),
        project=payload.get("cwd"),
        project_unverified=payload.get("project_unverified") is True,
        rule_marker=body.get("rule_marker"),
        clock=body.get("clock"),
        times=moments,
        clocks=[clocks.get(moment) for moment in moments],
    )
