"""Host declarations and their common interpretation for hooks, records and identity.

Payloads name sessions, never principals. Only installation grants approve the person behind a surface.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ..core.duplicate_collapse import strip_trailing_oai_citations
from ..host_registry import HOSTS as HOSTS
from ..host_registry import HostProfile as HostProfile


def _strip_envelope(text: str, open_pattern: str, close_tag: str, trailing: str) -> str:
    kept = []
    position = 0
    pattern = re.compile(open_pattern, re.MULTILINE)
    while (opening := pattern.search(text, position)) is not None:
        closing = text.find(close_tag, opening.end())
        if closing < 0:
            break
        kept.append(text[position : opening.start()])
        position = closing + len(close_tag)
        blank = re.match(trailing, text[position:])
        position += blank.end() if blank else 0
    return "".join([*kept, text[position:]]).strip() if kept else text


def _strip_leading_blocks(text: str, blocks: tuple[str, ...], trailing: str) -> str:
    """Remove host-authored unwrapped blocks anchored at the start of a message."""
    if not blocks:
        return text
    stripped = False
    while True:
        for block in blocks:
            match = re.match(rf"\s*(?:{block})(?:{trailing})", text)
            if match is not None and match.end() > 0:
                text = text[match.end() :]
                stripped = True
                break
        else:
            break
    return text.strip() if stripped else text


def person_text(host: str, text: str, *, record: bool = False) -> str:
    """Remove complete host envelopes; a record may require an explicit user block."""
    profile = HOSTS[host]
    if profile.leading_blocks:
        text = _strip_leading_blocks(text, profile.leading_blocks, profile.reminder_trailing)
    if profile.reminder_open is not None:
        text = _strip_envelope(text, profile.reminder_open, profile.reminder_close, profile.reminder_trailing)
    for open_pattern, close_tag in profile.extra_envelopes:
        text = _strip_envelope(text, open_pattern, close_tag, profile.reminder_trailing)
    if profile.leading_blocks:
        text = _strip_leading_blocks(text, profile.leading_blocks, profile.reminder_trailing)
    if profile.query_block is not None:
        queries = re.findall(profile.query_block, text, re.DOTALL)
        if record:
            return "\n".join(query.strip() for query in queries if query.strip())
        return (queries[-1] if queries else text).strip()
    return text


def _suggestion_prompt(profile: HostProfile, text: str) -> bool:
    if profile.suggestion_frame and re.match(profile.suggestion_frame, text, re.IGNORECASE):
        return True
    return bool(
        profile.suggestion_topic
        and profile.suggestion_headings
        and text.startswith("#")
        and len(text) >= 8000
        and re.search(profile.suggestion_topic, text[:600], re.IGNORECASE)
        and len(
            {
                heading.strip("# \t").lower()
                for heading in re.findall(profile.suggestion_headings, text, re.IGNORECASE | re.MULTILINE)
            }
        )
        >= 3
    )


def host_prompt(host: str, prompt: str) -> bool:
    """Recognize host-authored requests by their envelope, never an isolated topic word."""
    profile = HOSTS[host]
    text = prompt.lstrip()
    return text.startswith(profile.prompt_prefixes) or _suggestion_prompt(profile, text)


def agent_run(host: str, payload: dict[str, Any]) -> bool:
    """Recognize a subagent where the host distinguishes it from the visible conversation."""
    profile = HOSTS[host]
    agent, record = payload.get("agent_id"), payload.get("transcript_path")
    return bool(
        (profile.subagent_prefix and type(agent) is str and agent.strip().startswith(profile.subagent_prefix))
        or (profile.subagent_path and type(record) is str and re.search(profile.subagent_path, record))
    )


def claude_code_person_text(text: str) -> str:
    """The visible person's words in a Claude Code envelope."""
    return person_text("claude-code", text)


def workbuddy_person_text(text: str) -> str:
    """The current visible prompt in a WorkBuddy envelope."""
    return person_text("workbuddy", text)


def workbuddy_record_words(text: str) -> str:
    """All visible user blocks in a WorkBuddy record."""
    return person_text("workbuddy", text, record=True)


def is_task_notification(text: str) -> bool:
    """Whether the complete Claude Code prompt is a host notice."""
    return host_prompt("claude-code", text)


def is_workbuddy_notice(text: str) -> bool:
    """Whether the complete WorkBuddy prompt is a host notice."""
    return host_prompt("workbuddy", text)


def is_codex_suggestions_prompt(text: str) -> bool:
    """Whether the complete Codex prompt is an application suggestion request."""
    return _suggestion_prompt(HOSTS["codex"], text.lstrip())


def is_workbuddy_agent_run(payload: dict[str, Any]) -> bool:
    """Whether a WorkBuddy event belongs to a subagent."""
    return agent_run("workbuddy", payload)


def strip_codex_citations(message: str) -> str:
    """Remove trailing host memory-citation envelopes that Codex appends to rollout output_text."""
    return strip_trailing_oai_citations(message)


def is_codex_suggestions_reply(message: str) -> bool:
    """Recognize a JSON reply containing only suggested next activity."""
    text = message.strip()
    if not text.startswith("{") or len(text) > 65536:
        return False
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        return False
    if not isinstance(value, dict) or len(value) != 1:
        return False
    return any(isinstance(value.get(key), shape) for key, shape in HOSTS["codex"].generated_reply_shapes)


# Hermes uses compact snapshots and bounded gzip bodies on the existing remote channel.
HERMES_MAX_WIRE_BYTES = 8 * 1024 * 1024
HERMES_MAX_FACT_BYTES = 64 * 1024 * 1024

HERMES_BINDING_FIELDS = frozenset(
    {
        "platform",
        "agent_identity",
        "agent_workspace",
        "agent_context",
        "user_id",
        "user_id_alt",
        "user_name",
        "chat_type",
        "chat_id",
        "thread_id",
        "gateway_session_key",
        "parent_session_id",
        "local_account_principal",
    }
)
