"""Exercise the Codex capture and recall hook against an isolated store."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import pytest

from tests.v11_support import replay_capture_inbox

FACT = "The `north_gate_valve` uses a fluororubber `pressure_seal`."
QUESTION = "What material does the `north_gate_valve` use for its `pressure_seal`?"


def _hook(hook, project, session, event, *, turn=None, **fields):
    """Send a native event and return the context the host receives."""
    payload = {"hook_event_name": event, "session_id": session, "cwd": str(project), **fields}
    if turn is not None:
        payload["turn_id"] = turn
    response = hook.handle_payload(payload)
    return response.get("hookSpecificOutput", {}).get("additionalContext", "")


def _prompt(hook, project, session, turn, prompt):
    return _hook(hook, project, session, "UserPromptSubmit", turn=turn, prompt=prompt)


def _flush(hook, project, session):
    """Drain the fixture's capture inbox with the real client replay authorization."""
    audience = hook.audience_of({"cwd": str(project)})
    context = hook.context(audience, session, "human_direct")
    replay_capture_inbox(hook.core, context, host="client")
    return context


def _capture_source(hook, project, session, turn, content):
    """Capture a synthetic user statement and return its persisted reference and revision."""
    _prompt(hook, project, session, turn, content)
    context = _flush(hook, project, session)
    with hook.core.storage.read(context) as tx:
        ((ref, revision),) = tx._check().execute(
            "SELECT event_id, source_revision FROM source_events WHERE session_id=? AND role='user' AND content=?",
            (session, content),
        )
    return ref, revision


def test_captured_turns_are_durable_and_delivery_is_scoped_to_the_session(handler):
    hook, project, _ = handler
    ref, revision = _capture_source(hook, project, "TEST-source", "seed", FACT)
    session = "TEST-reader"

    first = _prompt(hook, project, session, "first", QUESTION)
    assert ref in first and "fluororubber" in first
    reply = "I found the valve specification."
    _hook(hook, project, session, "Stop", turn="first", last_assistant_message=reply)

    unrelated = "Please sketch a lighthouse for the exhibit."
    assert ref not in _prompt(hook, project, session, "unrelated", unrelated)
    # A second matching query distinguishes ledger suppression from an irrelevant query.
    followup = "Which material was used for the `north_gate_valve` and its `pressure_seal`?"
    assert ref not in _prompt(hook, project, session, "followup", followup)
    fresh = _prompt(hook, project, "TEST-new-reader", "first", followup)
    assert ref in fresh and "fluororubber" in fresh

    context = _flush(hook, project, session)
    with hook.core.storage.read(context) as tx:
        conn = tx._check()
        captured = conn.execute("SELECT role, content FROM source_events WHERE session_id=?", (session,)).fetchall()
        delivered = conn.execute(
            "SELECT revision, source, delivery_level FROM session_brief_injections WHERE session_id=? AND object_ref=?",
            (session, ref),
        ).fetchall()
    assert sorted(map(tuple, captured)) == sorted(
        [("user", QUESTION), ("assistant", reply), ("user", unrelated), ("user", followup)]
    )
    assert list(map(tuple, delivered)) == [(revision, "question", "full")]


def test_project_instructions_suppress_recalled_rule_restatements(handler):
    hook, project, _ = handler
    rule = "The lighthouse inspection checklist must be archived before each rehearsal."
    fact = "The lighthouse inspection checklist is stored in the amber binder."
    query = "What do we know about the lighthouse inspection checklist?"
    session = "TEST-checklist-source"
    rule_ref, _ = _capture_source(hook, project, session, "rule", rule)
    fact_ref, _ = _capture_source(hook, project, session, "location", fact)

    baseline = _prompt(hook, project, "TEST-without-instructions", "first", query)
    assert rule_ref in baseline and fact_ref in baseline

    instructions = project / "AGENTS.md"
    instructions.write_text(f"- {rule}\n", encoding="utf-8")
    # A host instruction snapshot only includes files predating the observed session start.
    before_start = time.time() - 60
    os.utime(instructions, (before_start, before_start))
    session = "TEST-with-instructions"
    _hook(hook, project, session, "SessionStart", source="startup")

    recalled = _prompt(hook, project, session, "first", query)
    assert fact_ref in recalled
    assert rule_ref not in recalled


def test_generic_prompts_inject_nothing_but_a_fact_question_recalls_the_answer(handler):
    hook, project, _ = handler
    ref, _ = _capture_source(hook, project, "TEST-source", "seed", FACT)
    session = "TEST-reader"
    assert _prompt(hook, project, session, "greeting", "在吗") == ""
    assert _prompt(hook, project, session, "steering", "Proceed as you see fit") == ""
    recalled = _prompt(hook, project, session, "question", QUESTION)
    assert ref in recalled and "fluororubber" in recalled


@pytest.mark.parametrize("relative_path", ["CHANGELOG.md", "README.md", "docs/configuration.md"])
def test_public_documentation_hygiene(relative_path):
    root = Path(__file__).resolve().parents[3]
    forbidden = re.compile(
        r"(?<!\w)[a-z]:[\\/]|\\\\[^\\\s]+\\|/(?:home|users)/|(?<![\w.])100\.6[4]\."
        r"|\b(?:tian(?:ji|shu|quan|xuan)|yu[h]eng|bei[d]ou|[j]oy|w4[1]09)\b"
        r"|\b(?:[a]stra|[s]ol|[n]eon|[f]able)\b"
        r"|co-authored-by:\s*(?:claude|codex|cursor|antigravity)"
        r"|\b(?:TO[D]O|TB[D])\b|待[定确认]|暂[定]",
        re.IGNORECASE,
    )
    lines = (root / relative_path).read_text(encoding="utf-8").splitlines()
    violations = [number for number, line in enumerate(lines, start=1) if forbidden.search(line)]
    assert not violations, f"{relative_path} contains nonpublic text or unfinished markers on lines {violations}"
