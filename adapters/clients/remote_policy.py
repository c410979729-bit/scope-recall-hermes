"""Stateless remote-client privacy eligibility, owner-command detection, and payload filtering."""

from __future__ import annotations

from typing import Any

from ...core.private import notice_for_mode, parse_recording_command
from ...host_registry import remote_hook_wire
from ...runtime.remote_clock import prompt_times
from ..host_profiles import agent_run
from . import transcript
from .boundary import IN_CONTEXT_FIELD


def owner_prompt(host: str, payload: dict[str, Any]) -> bool:
    """Accept a host-attested direct user prompt, retaining every source field."""
    if payload.get("hook_event_name") != "UserPromptSubmit" or agent_run(host, payload):
        return False
    if payload.get("attachments") not in (None, []) or payload.get("record") is not None:
        return False
    if remote_hook_wire(host) == "antigravity":
        return False
    if host == "dsh" and payload.get("scope_recall_command_eligible") is False:
        return False
    role = payload.get("role")
    origin = payload.get("origin")
    source = payload.get("source")
    if isinstance(source, dict):
        source = source.get("kind")
    return role in (None, "user") and origin in (None, "human_direct") and source in (None, "user", "human_direct")


def direct_owner_command(body: dict[str, Any], host: str) -> bool:
    """Check the entire fresh owner-command envelope before accepting it."""
    payload = body.get("payload")
    return bool(
        isinstance(payload, dict)
        and body.get("direct_owner_command") is True
        and body.get("fresh_observation") is True
        and "record" not in body
        and owner_prompt(host, payload)
        and parse_recording_command(payload.get("prompt"))
    )


def _private_drop(state: dict[str, Any], event: object) -> bool:
    """Whether this hook must not be sent: full blocks everything; read-only keeps only the prompt's recall."""
    if state.get("recall_blocked"):
        return True
    if not state.get("capture_blocked"):
        return False
    return not (state.get("mode") == "read-only" and event == "UserPromptSubmit")


def _strip_refused_record_lines(
    body: dict[str, Any], payload: dict[str, Any], decisions: dict[Any, bool]
) -> list[dict[str, Any]]:
    """Replace refused record entries with None while collecting refused replies for payload scrubbing."""
    refused_replies: list[dict[str, Any]] = []
    record = body.get("record")
    if isinstance(record, dict):
        body["record"] = {
            **record,
            "lines": [
                [end, None if isinstance(said, dict) and decisions.get(said.get("occurred_at"), True) else said]
                for end, said in record.get("lines", [])
            ],
        }
        refused_replies.extend(
            said
            for _end, said in record.get("lines", [])
            if isinstance(said, dict) and decisions.get(said.get("occurred_at"), True)
        )
    if isinstance(payload.get("record"), list):
        lines = dict(transcript.dsh_lines(payload["record"]))
        refused_replies.extend(
            dict(id=said.entry_id, text=said.text, role=said.role)
            for said in lines.values()
            if said is not None and decisions.get(said.occurred_at, True)
        )
        payload["record"] = [
            None if (said := lines.get(index)) is not None and decisions.get(said.occurred_at, True) else row
            for index, row in enumerate(payload["record"], start=1)
        ]
    return refused_replies


def _has_surviving_record_lines(body: dict[str, Any], payload: dict[str, Any]) -> bool:
    """Whether any non-private transcript line survived stripping in standard or dsh record payloads."""
    record = body.get("record")
    if isinstance(record, dict) and any(isinstance(said, dict) for _end, said in record.get("lines", ())):
        return True
    dsh_record = payload.get("record")
    return isinstance(dsh_record, list) and any(said is not None for _idx, said in transcript.dsh_lines(dsh_record))


def _scrub_private_observation(payload: dict[str, Any]) -> None:
    """Remove only the private current-turn observation while keeping surviving pre-private record lines."""
    payload.pop("last_assistant_message", None)
    payload.pop("reply_id", None)
    payload.pop("attachments", None)
    if payload.get("hook_event_name") != "UserPromptSubmit":
        payload.pop("prompt", None)


def eligible_body(
    body: dict[str, Any], state: dict[str, Any], host: str | None = None, *, historical: bool = False
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Translate per-event Core decisions to content-free record lines, preserving cursor progress."""
    decisions = state.get("event_decisions") or {}
    body, state = dict(body), dict(state)
    payload = dict(body["payload"])
    refused_replies = _strip_refused_record_lines(body, payload, decisions)
    if any(
        said.get("role") == "assistant"
        and (
            (payload.get("reply_id") is not None and said.get("id", said.get("entry_id")) == payload.get("reply_id"))
            or said.get("text") == payload.get("last_assistant_message")
        )
        for said in refused_replies
    ):
        payload.pop("last_assistant_message", None)
        payload.pop("reply_id", None)
    body["payload"] = payload
    moments = prompt_times(body, body.get("observed_at"), host) or [None]
    private_rules = bool(state.get("private_rules"))
    if decisions or (None in moments and private_rules):
        live_block = False if historical else state.get("mode") != "none"
        state["capture_blocked"] = live_block or any(decisions.get(t, True) for t in moments)
    full = state.get("full_event_decisions") or {}
    full_hit = any(full.get(t, private_rules if t is None else False) for t in moments)
    if historical and (decisions or (None in moments and private_rules)):
        state["recall_blocked"] = full_hit
    elif full_hit:
        # Read-only permits ordinary questions, never the replay of words from
        # a full interval or an undated question that could belong to one.
        state["recall_blocked"] = True
    if (
        payload.get("hook_event_name") != "UserPromptSubmit"
        and _has_surviving_record_lines(body, payload)
        and (state.get("capture_blocked") or state.get("recall_blocked"))
    ):
        _scrub_private_observation(payload)
        state["capture_blocked"] = False
        state["recall_blocked"] = False
        state["record_only_scrubbed"] = True
    return body, state


def _full_private_notice(state: dict[str, Any], event: object) -> dict[str, Any] | None:
    """Return the host notice for a full private prompt without sending its content."""
    if event == "UserPromptSubmit" and state.get("mode") == "full":
        return {
            "result": {
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": notice_for_mode("full") or "",
                }
            }
        }
    return None


def _recall_only(body: dict[str, Any], host: str | None = None) -> dict[str, Any]:
    """Read-only prompts carry only the question and its routing metadata."""
    fields = {
        "hook_event_name",
        "session_id",
        "turn_id",
        "prompt_id",
        "cwd",
        "project_unverified",
        "prompt",
        IN_CONTEXT_FIELD,
    }
    if remote_hook_wire(host) == "antigravity":
        fields.add("occurred_at")
    if host == "workbuddy":
        fields.update(("agent_id", "generation_id"))
    return {**body, "payload": {key: value for key, value in body["payload"].items() if key in fields}}


__all__ = [
    "_full_private_notice",
    "_private_drop",
    "_recall_only",
    "direct_owner_command",
    "eligible_body",
    "owner_prompt",
]
