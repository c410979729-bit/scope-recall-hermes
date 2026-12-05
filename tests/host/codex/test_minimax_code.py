"""MiniMax Code hooks, compatible transcripts, plugin installs, setup, and remote transport on synthetic entries."""

from __future__ import annotations

import hashlib
import json
import socket
import sqlite3
import sys
import threading
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from scope_recall import host_registry
from scope_recall.adapters.clients import remote_client, remote_hook_input, remote_server, transcript
from scope_recall.adapters.clients.boundary import IN_CONTEXT_FIELD
from scope_recall.adapters.clients.config import load_shared_client
from scope_recall.adapters.clients.handler import CodexHookHandler
from scope_recall.adapters.clients.mcp_server import CodexMCPServer
from scope_recall.adapters.clients.remote_hook_input import _record_part, _with_context_since
from scope_recall.adapters.hermes.installation import build_installation_manifest
from scope_recall.adapters.shared_entries import (
    attach_shared_entry,
    attach_shared_record,
    client_entry_record,
    new_shared_payload,
    read_shared_payload,
    write_shared_payload,
)
from scope_recall.maintenance import install_minimax_code, install_remote
from scope_recall.maintenance.doctor import run_doctor
from scope_recall.maintenance.install import apply_install, apply_uninstall, plan_install, plan_uninstall
from scope_recall.maintenance.install_common import InstallError
from scope_recall.maintenance.setup import build_plan
from scope_recall.maintenance.setup import parser as setup_parser
from scope_recall.maintenance.setup_apply import apply_setup
from scope_recall.maintenance.setup_existing import existing_entry_home
from scope_recall.maintenance.setup_verify import _client as verify_client

NOW = "2026-12-04T08:00:00Z"
SECRET_FACT = "TEST minimax deployment codename is SILVER-PINE-42."


def _iso_now(offset_seconds: float = 0.0) -> str:
    return (datetime.now(UTC) + timedelta(seconds=offset_seconds)).isoformat().replace("+00:00", "Z")


def _compatible_path(directory: Path, session_id: str) -> Path:
    key = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:32]
    return directory / f"{key}.compatible.jsonl"


def _row(
    session_id: str,
    index: int,
    *,
    role: str,
    content: object,
    timestamp: str,
    parent: str | None = None,
    row_type: str | None = None,
    extra: dict | None = None,
) -> dict:
    payload: dict = {
        "uuid": f"projection-{index}-deadbeef0000{index:04x}",
        "parentUuid": parent,
        "sessionId": session_id,
        "timestamp": timestamp,
        "type": row_type or role,
        "message": {"role": role, "content": content},
    }
    if extra:
        payload.update(extra)
    return payload


@pytest.fixture
def minimax_store(tmp_path, monkeypatch):
    """Attach two synthetic MiniMax Code entries to one shared store without external models."""
    monkeypatch.setattr(CodexHookHandler, "ensure_runtime", lambda *a, **k: None)
    root = tmp_path / "store"
    write_shared_payload(root, new_shared_payload(root, agent_id="TEST-agent"))
    seed = tmp_path / "seed"
    seed.mkdir()
    attach_shared_entry(
        root,
        build_installation_manifest(
            seed, agent_id="TEST-agent", user_id="TEST-owner", agent_workspace="TEST-workspace"
        ),
        entry_id="seed",
        display_name="TEST seed",
        now=NOW,
    )
    scope = next(row for row in read_shared_payload(root)["entries"][0]["audiences"] if row["kind"] == "owner_private")
    homes = [tmp_path / "home with space 中文", tmp_path / "home-two"]
    for index, home in enumerate(homes):
        attach_shared_record(
            root,
            client_entry_record(
                host="minimax-code",
                home=home,
                entry_id=f"test-mm-{index}",
                display_name=f"TEST MiniMax {index}",
                attached_at=NOW,
                allowed_scope_ids=scope["allowed_scope_ids"],
                writable_scope_ids=scope["writable_scope_ids"],
                capture_scope_id=scope["capture_scope_id"],
            ),
            now=NOW,
        )
    return root, homes


def _stored_rows(root: Path) -> list[tuple[str, str, str]]:
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        return db.execute("SELECT role, content, origin FROM source_events ORDER BY rowid").fetchall()


def test_minimax_local_install_exec_form_conflicts_existing_and_uninstall(minimax_store, tmp_path):
    _root, [home, _other] = minimax_store
    target = home / "plugins" / "scope-recall"
    env_file = tmp_path / "creds.env"
    env_file.write_text("TEST_KEY=placeholder\n", encoding="utf-8")

    plan = plan_install(
        target_plugin_dir=target,
        instance_root=home,
        project_root=None,
        agent_id="TEST-agent",
        python_executable=Path(sys.executable),
        host="minimax-code",
        env_file=env_file,
    )
    assert not plan.conflicts, plan.conflicts
    result = apply_install(plan)
    assert result.files_written

    manifest = json.loads((target / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "scope-recall"
    assert manifest["displayName"] == "Scope Recall"
    assert manifest["hooks"] == "./hooks/hooks.json"
    # MiniMax Code loads root .mcp.json automatically and emits MCP_SERVER_DUPLICATE if manifest.mcpServers names it.
    assert "mcpServers" not in manifest

    hooks = json.loads((target / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
    assert set(hooks) == {"SessionStart", "UserPromptSubmit", "Stop", "SessionEnd"}
    for _event, entries in hooks.items():
        handler = entries[0]["hooks"][0]
        assert handler["type"] == "command"
        assert handler["command"] == Path(sys.executable).as_posix()
        assert isinstance(handler["args"], list)
        assert handler["args"][handler["args"].index("--host") + 1] == "minimax-code"
        assert handler["args"][handler["args"].index("--home") + 1] == home.as_posix()
        assert handler["args"][handler["args"].index("--env-file") + 1] == env_file.as_posix()
        assert type(handler["timeout"]) is int and 1 <= handler["timeout"] <= 10
    assert hooks["SessionEnd"][0]["hooks"][0]["timeout"] == 3

    mcp_servers = json.loads((target / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    assert list(mcp_servers) == ["scope_recall"]
    mcp = mcp_servers["scope_recall"]
    assert mcp["type"] == "stdio"
    assert mcp["command"] == Path(sys.executable).as_posix()
    assert mcp["args"][mcp["args"].index("--host") + 1] == "minimax-code"

    # Exercise setup_existing._mcp_home on an unattached home so attachment.json does not short-circuit.
    clean_home = tmp_path / "unattached-minimax-home"
    clean_home.mkdir()
    assert existing_entry_home("minimax-code", clean_home, target, user_root=tmp_path) == home

    # Existing installations using the legacy hyphenated key remain discoverable during upgrade.
    legacy_target = tmp_path / "legacy-plugin"
    legacy_target.mkdir()
    (legacy_target / ".mcp.json").write_text(json.dumps({"mcpServers": {"scope-recall": mcp}}), encoding="utf-8")
    assert existing_entry_home("minimax-code", clean_home, legacy_target, user_root=tmp_path) == home

    # A remote .mcp.json (unsupported module for local setup) must be preserved/refused.
    remote_target = tmp_path / "remote-plugin"
    remote_target.mkdir()
    (remote_target / ".mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "scope_recall": {
                        "type": "stdio",
                        "command": Path(sys.executable).as_posix(),
                        "args": ["-I", "-B", "-m", "scope_recall.adapters.codex.remote_client", "mcp"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(InstallError, match="unsupported module"):
        existing_entry_home("minimax-code", clean_home, remote_target, user_root=tmp_path)

    skill_text = (target / "skills" / "scope-recall-memory" / "SKILL.md").read_text(encoding="utf-8")
    assert "MiniMax Code" in skill_text

    # Unrelated file inside plugin dir triggers a planning conflict.
    foreign = target / "stray.txt"
    foreign.write_text("foreign", encoding="utf-8")
    conflict_plan = plan_install(
        target_plugin_dir=target,
        instance_root=home,
        project_root=None,
        agent_id="TEST-agent",
        python_executable=Path(sys.executable),
        host="minimax-code",
        env_file=env_file,
    )
    assert any("unrelated plugin file" in item for item in conflict_plan.conflicts)
    foreign.unlink()

    # Reinstall stays idempotent and keeps matching artifacts.
    second = plan_install(
        target_plugin_dir=target,
        instance_root=home,
        project_root=None,
        agent_id="TEST-agent",
        python_executable=Path(sys.executable),
        host="minimax-code",
        env_file=env_file,
    )
    assert not second.conflicts

    # Uninstall removes plugin artifacts while preserving the shared-store attachment.
    uninstall = apply_uninstall(plan_uninstall(instance_root=home))
    assert uninstall.memory_retained is True
    assert not (target / "hooks" / "hooks.json").exists()
    assert (home / "scope-recall" / "attachment.json").is_file()


def test_minimax_transcript_parsing_envelopes_guards_and_compaction(tmp_path):
    session_id = "mm-session-abc"
    record = _compatible_path(tmp_path, session_id)
    wrong_name = tmp_path / f"{session_id}.jsonl"
    wrong_name.write_text("", encoding="utf-8")

    rows = [
        # Sidechain row with a child sessionId must be ignored without deadlocking the cursor.
        _row(
            "subagent-session-xyz",
            0,
            role="user",
            content=[{"type": "text", "text": "subagent prompt"}],
            timestamp="2026-12-04T08:00:50.000Z",
            extra={"isSidechain": True},
        ),
        # User row with toolUseResult=null, PTC preamble, host envelopes, and image placeholder.
        _row(
            session_id,
            1,
            role="user",
            content=[
                {"type": "text", "text": "[image omitted: image/png]"},
                {
                    "type": "text",
                    "text": (
                        "PTC is enabled for this turn. Use run_code with await tools.<name>(args) "
                        "for eligible ordinary tools and explicitly return a JSON result. "
                        "Keep the visible control tools as direct calls. Do not call run_code from inside run_code. "
                        "These tools are only callable inside run_code in this turn: "
                        "read, mcp__scope_recall__recall.\n\n"
                        "<system-reminder>\nworkspace facts\n</system-reminder>\n\n"
                        "<plugin-hook-context>\nMemory evidence follows...\n</plugin-hook-context>\n\n"
                        "Hello from MiniMax discussing <system-reminder> inline"
                    ),
                },
            ],
            timestamp="2026-12-04T08:01:00.000Z",
            extra={"toolUseResult": None},
        ),
        # Assistant row with serialized thinking JSON (from the host transcript serializer) plus visible text.
        _row(
            session_id,
            2,
            role="assistant",
            content=[
                {
                    "type": "text",
                    "text": json.dumps(
                        {"type": "thinking", "thinking": "internal thought", "thinkingSignature": "sig-1"}
                    ),
                },
                {"type": "text", "text": "Checking files now."},
                {"type": "tool_use", "id": "call-1", "name": "read", "input": {"path": "a.py"}},
            ],
            timestamp="2026-12-04T08:01:05.000Z",
        ),
        # Assistant tool-only turn with only serialized thinking JSON must be dropped completely.
        _row(
            session_id,
            21,
            role="assistant",
            content=[
                {
                    "type": "text",
                    "text": json.dumps({"type": "thinking", "thinking": "calling another tool"}),
                },
                {"type": "tool_use", "id": "call-2", "name": "grep", "input": {"pattern": "x"}},
            ],
            timestamp="2026-12-04T08:01:05.500Z",
        ),
        # Standalone PTC compaction reminder and image-only user rows leave no visible user text.
        _row(
            session_id,
            22,
            role="user",
            content=[
                {
                    "type": "text",
                    "text": (
                        "PTC is enabled for this turn. Use run_code with await tools.<name>(args) "
                        "for eligible ordinary tools and explicitly return a JSON result. "
                        "Keep the visible control tools as direct calls. Do not call run_code from inside run_code."
                    ),
                }
            ],
            timestamp="2026-12-04T08:01:05.700Z",
        ),
        _row(
            session_id,
            23,
            role="user",
            content=[{"type": "text", "text": "[image omitted: image/jpeg]"}],
            timestamp="2026-12-04T08:01:05.800Z",
        ),
        # Ordinary JSON assistant output and mid-message PTC quote are preserved verbatim.
        _row(
            session_id,
            24,
            role="assistant",
            content=[{"type": "text", "text": json.dumps({"status": "ok", "count": 2})}],
            timestamp="2026-12-04T08:01:05.900Z",
        ),
        _row(
            session_id,
            3,
            role="user",
            content=[{"type": "tool_result", "tool_use_id": "call-1", "content": [{"type": "text", "text": "secret"}]}],
            timestamp="2026-12-04T08:01:06.000Z",
            extra={"toolUseResult": [{"type": "text", "text": "secret"}]},
        ),
        # Reminder wrapped around a task-notification must be recognized and dropped.
        _row(
            session_id,
            4,
            role="user",
            content=[
                {
                    "type": "text",
                    "text": "<system-reminder>ctx</system-reminder>\n<task-notification>done</task-notification>",
                }
            ],
            timestamp="2026-12-04T08:01:07.000Z",
        ),
        # Queued prompt rejection envelope alone leaves no user text.
        _row(
            session_id,
            5,
            role="user",
            content=[
                {
                    "type": "text",
                    "text": (
                        "<plugin-hook-rejection>\nA Plugin Hook rejected this queued prompt.\n</plugin-hook-rejection>"
                    ),
                }
            ],
            timestamp="2026-12-04T08:01:07.500Z",
        ),
        # System row omitting sessionId must not break transcript.read.
        {
            "uuid": "projection-6-deadbeef00000006",
            "parentUuid": None,
            "timestamp": "2026-12-04T08:01:08.000Z",
            "type": "system",
            "subtype": "plugin_hook_context",
            "message": {"role": "user", "content": [{"type": "text", "text": "system custom row"}]},
        },
    ]
    record.write_text("\n".join(json.dumps(item) for item in rows) + "\n", encoding="utf-8")

    assert transcript.minimax_code_record_path(str(record), session_id) == record.resolve()
    assert transcript.minimax_code_record_path(str(record), f" {session_id} ") == record.resolve()
    assert transcript.minimax_code_record_path(str(wrong_name), session_id) is None
    assert transcript.minimax_code_record_path(str(record), "other-session") is None
    assert transcript.minimax_code_record_path("relative.compatible.jsonl", session_id) is None
    # Embedded null bytes and lone surrogates fail closed without raising.
    assert transcript.minimax_code_record_path(str(record) + "\x00", session_id) is None
    assert transcript.minimax_code_record_path(str(record), "bad-\ud800-id") is None
    assert transcript.minimax_code_record_path(str(record), "   ") is None

    page = transcript.read(record, 0, rows=transcript.minimax_code_said, session_id=session_id)
    visible = [entry for _end, entry in page if entry is not None]
    assert [(entry.role, entry.text) for entry in visible] == [
        ("user", "Hello from MiniMax discussing <system-reminder> inline"),
        ("assistant", "Checking files now."),
        ("assistant", '{"status": "ok", "count": 2}'),
    ]
    # context_since skips leading sidechain row and verifies sessionId.
    assert (
        transcript.context_since(record, record_format="minimax-code", session_id=session_id) == "2026-12-04T08:01:00Z"
    )
    assert transcript.context_since(record, record_format="minimax-code", session_id="other-session") is None

    # Explicit compactionSummary system checkpoint moves context_since forward even without full rewrite.
    summary_row = _row(
        session_id,
        7,
        role="user",
        row_type="system",
        content=[{"type": "text", "text": "checkpoint summary"}],
        timestamp="2026-12-04T08:20:00.000Z",
        extra={"subtype": "compactionSummary"},
    )
    record.write_text(record.read_text(encoding="utf-8") + json.dumps(summary_row) + "\n", encoding="utf-8")
    assert (
        transcript.context_since(record, record_format="minimax-code", session_id=session_id) == "2026-12-04T08:20:00Z"
    )

    # Full in-place compaction rewrite resets cursor and updates context_since.
    cursor = transcript.Cursor(tmp_path / "state", session_id, record)
    cursor.save(page[-1][0])
    assert cursor.load() == page[-1][0]
    compacted_row = _row(
        session_id,
        0,
        role="user",
        content=[{"type": "text", "text": "Post-compaction question"}],
        timestamp="2026-12-04T08:30:00.000Z",
    )
    record.write_text(json.dumps(compacted_row) + "\n", encoding="utf-8")
    assert cursor.load() == 0
    assert (
        transcript.context_since(record, record_format="minimax-code", session_id=session_id) == "2026-12-04T08:30:00Z"
    )

    # Mismatched sessionId on a main-session visible row fails closed for both read() and context_since().
    spoofed = _row(
        "wrong-session",
        0,
        role="user",
        content=[{"type": "text", "text": "spoof"}],
        timestamp="2026-12-04T08:31:00.000Z",
    )
    record.write_text(json.dumps(spoofed) + "\n", encoding="utf-8")
    assert transcript.context_since(record, record_format="minimax-code", session_id=session_id) is None
    with pytest.raises(ValueError, match="record_session_mismatch"):
        transcript.read(record, 0, rows=transcript.minimax_code_said, session_id=session_id)


def test_minimax_hook_round_trip_dedupe_self_poison_guard_and_mcp(minimax_store, tmp_path):
    root, [home, _other] = minimax_store
    session_1 = "mm-sess-1"
    record_1 = _compatible_path(tmp_path / "transcripts", session_1)
    record_1.parent.mkdir(parents=True, exist_ok=True)
    record_1.write_text("", encoding="utf-8")
    cwd = str(tmp_path)

    with closing(CodexHookHandler.from_home(str(home), "minimax-code")) as handler:
        assert (
            handler.handle_payload(
                {
                    "hook_event_name": "SessionStart",
                    "session_id": session_1,
                    "transcript_path": str(record_1),
                    "cwd": cwd,
                    "source": "startup",
                }
            )
            == {}
        )

        # UserPromptSubmit receives raw prompt; Stop transcript wraps it in <system-reminder> + <plugin-hook-context>.
        t_prompt = _iso_now()
        handler.handle_payload(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": session_1,
                "prompt_id": "turn-1",
                "transcript_path": str(record_1),
                "cwd": cwd,
                "prompt": f"<system-reminder>internal state</system-reminder>\n{SECRET_FACT}",
            }
        )
        assert (
            handler.handle_payload(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": session_1,
                    "prompt_id": "turn-notice",
                    "transcript_path": str(record_1),
                    "cwd": cwd,
                    "prompt": "<task-notification>job done</task-notification>",
                }
            )
            == {}
        )

        # Simulate MiniMax Code writing PTC preamble + <system-reminder> + <plugin-hook-context> and
        # serialized thinking JSON blocks into .compatible.jsonl.
        injected_user_text = (
            "PTC is enabled for this turn. Use run_code with await tools.<name>(args) "
            "for eligible ordinary tools and explicitly return a JSON result. "
            "Keep the visible control tools as direct calls. Do not call run_code from inside run_code. "
            "These tools are only callable inside run_code in this turn: read, mcp__scope_recall__recall.\n\n"
            "<system-reminder>\nruntime facts\n</system-reminder>\n\n"
            "<plugin-hook-context>\nMemory evidence follows: PRIOR-RECALLED-NOISE\n</plugin-hook-context>\n\n"
            f"{SECRET_FACT}"
        )
        transcript_rows = [
            _row(
                session_1,
                0,
                role="user",
                content=[{"type": "text", "text": injected_user_text}],
                timestamp=t_prompt,
            ),
            _row(
                session_1,
                1,
                role="assistant",
                content=[
                    {"type": "text", "text": json.dumps({"type": "thinking", "thinking": "SECRET-THOUGHT-1"})},
                    {"type": "text", "text": "Intermediate note: checking SILVER-PINE-42 config."},
                ],
                timestamp=_iso_now(0.5),
            ),
            _row(
                session_1,
                2,
                role="user",
                content=[{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "raw"}]}],
                timestamp=_iso_now(1.0),
                extra={"toolUseResult": [{"type": "text", "text": "raw"}]},
            ),
            _row(
                session_1,
                25,
                role="assistant",
                content=[
                    {"type": "text", "text": json.dumps({"type": "thinking", "thinking": "SECRET-THOUGHT-TOOL-ONLY"})},
                    {"type": "tool_use", "id": "t2", "name": "read", "input": {"path": "x"}},
                ],
                timestamp=_iso_now(1.2),
            ),
            _row(
                session_1,
                3,
                role="assistant",
                content=[
                    {"type": "text", "text": json.dumps({"type": "thinking", "thinking": "SECRET-THOUGHT-FINAL"})},
                    {"type": "text", "text": "Noted SILVER-PINE-42."},
                ],
                timestamp=_iso_now(1.5),
            ),
        ]
        record_1.write_text("\n".join(json.dumps(item) for item in transcript_rows) + "\n", encoding="utf-8")

        assert (
            handler.handle_payload(
                {
                    "hook_event_name": "Stop",
                    "session_id": session_1,
                    "prompt_id": "turn-1",
                    "transcript_path": str(record_1),
                    "cwd": cwd,
                    "last_assistant_message": "Noted SILVER-PINE-42.",
                }
            )
            == {}
        )

        # Stop with missing/empty last_assistant_message and SessionEnd (capped within 3 s budget) succeed cleanly.
        assert (
            handler.handle_payload(
                {
                    "hook_event_name": "Stop",
                    "session_id": session_1,
                    "prompt_id": "turn-empty",
                    "transcript_path": str(record_1),
                    "cwd": cwd,
                    "last_assistant_message": "",
                }
            )
            == {}
        )

        # Direct recording commands block via Claude-compatible decision envelope (pause then resume).
        block = handler.handle_payload(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": session_1,
                "prompt_id": "turn-pause",
                "transcript_path": str(record_1),
                "cwd": cwd,
                "prompt": "scope-recall pause",
            }
        )
        assert block.get("decision") == "block" and block.get("reason")
        resume = handler.handle_payload(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": session_1,
                "prompt_id": "turn-resume",
                "transcript_path": str(record_1),
                "cwd": cwd,
                "prompt": "scope-recall resume",
            }
        )
        assert resume.get("decision") == "block" and resume.get("reason")

        # SessionStart compact and SessionEnd run cleanly (with bounded SessionEnd budget <= 2.0 s).
        handler.handle_payload(
            {
                "hook_event_name": "SessionStart",
                "session_id": session_1,
                "transcript_path": str(record_1),
                "cwd": cwd,
                "source": "compact",
            }
        )
        budgets_seen: list[float] = []
        orig_deadline = handler._hook_deadline

        def spy_deadline(seconds: float) -> float:
            budgets_seen.append(seconds)
            return orig_deadline(seconds)

        handler._hook_deadline = spy_deadline
        assert (
            handler.handle_payload(
                {
                    "hook_event_name": "SessionEnd",
                    "session_id": session_1,
                    "transcript_path": str(record_1),
                    "cwd": cwd,
                    "reason": "exit",
                }
            )
            == {}
        )
        assert budgets_seen and budgets_seen[-1] <= 2.0

    # Verify strict deduplication (stored ONCE, never duplicated) and zero envelope self-poisoning.
    contents = [content for _role, content, _origin in _stored_rows(root)]
    assert contents.count(SECRET_FACT) == 1
    assert contents.count("Noted SILVER-PINE-42.") == 1
    assert contents.count("Intermediate note: checking SILVER-PINE-42 config.") == 1
    forbidden = (
        "PRIOR-RECALLED-NOISE",
        "PTC is enabled for this turn.",
        "SECRET-THOUGHT-",
        "<plugin-hook-context>",
        "<system-reminder>",
        "<task-notification>",
    )
    assert not any(marker in text for text in contents for marker in forbidden)
    assert "raw" not in contents

    # Second session automatically recalls the captured fact via hookSpecificOutput.additionalContext.
    session_2 = "mm-sess-2"
    record_2 = _compatible_path(tmp_path / "transcripts", session_2)
    record_2.write_text("", encoding="utf-8")
    with closing(CodexHookHandler.from_home(str(home), "minimax-code")) as handler:
        answer = handler.handle_payload(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": session_2,
                "prompt_id": "turn-recall",
                "transcript_path": str(record_2),
                "cwd": cwd,
                "prompt": "What is the minimax deployment codename?",
            }
        )
    hook_out = answer.get("hookSpecificOutput", {})
    assert hook_out.get("hookEventName") == "UserPromptSubmit"
    assert "SILVER-PINE-42" in hook_out.get("additionalContext", "")

    # Doctor accepts minimax-code entries and confirms zero envelope leakage.
    report = run_doctor(host="minimax-code", instance_root=home)
    assert report.host == "minimax-code"
    assert "owner_words_with_client_reminder" not in report.capability_gaps

    # Setup verification probe recalls through minimax-code without touching real stores.
    probe_answer = verify_client(home, "minimax-code", "mm-verify-probe", "What is the minimax deployment codename?")
    assert "SILVER-PINE-42" in probe_answer.get("hookSpecificOutput", {}).get("additionalContext", "")

    # MCP server for minimax-code exposes read + handoff tools and omits request-bound mutation tools.
    mcp_server = CodexMCPServer(load_shared_client(home, "minimax-code"), workspace=tmp_path)
    tool_names = {tool.name for tool in mcp_server.server._tool_manager.list_tools()}
    assert {"recall", "inspect", "profile", "trace", "entity", "status"} <= tool_names
    assert {"handoff_write", "handoff_list", "handoff_accept", "handoff_cancel"} <= tool_names
    assert not ({"revise", "forget", "propose_memory"} & tool_names)
    fake_ctx = SimpleNamespace(request_context=SimpleNamespace(meta=None))
    recalled = mcp_server.recall(fake_ctx, protocol_version="1.1", query="SILVER-PINE-42", mode="current", max_items=6)
    assert "SILVER-PINE-42" in json.dumps(recalled, ensure_ascii=False)


def test_minimax_record_reader_fails_closed_without_hook_cwd(minimax_store, tmp_path):
    _root, [home, _other] = minimax_store
    session = "mm-no-cwd"
    record = _compatible_path(tmp_path / "transcripts", session)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps(
            _row(
                session,
                0,
                role="assistant",
                content=[{"type": "text", "text": "No cwd reply"}],
                timestamp=_iso_now(),
            )
        )
        + "\n",
        encoding="utf-8",
    )
    with closing(CodexHookHandler.from_home(str(home), "minimax-code")) as handler:
        observed_identities: list[str] = []
        orig_context = handler.context

        def spy_context(*args, **kwargs):
            ctx = orig_context(*args, **kwargs)
            observed_identities.append(ctx.project_identity)
            return ctx

        handler.context = spy_context
        handler.handle_payload(
            {
                "hook_event_name": "Stop",
                "session_id": session,
                "prompt_id": "turn-nocwd",
                "transcript_path": str(record),
                "last_assistant_message": "",
            }
        )
    assert "unverified" in observed_identities


def _make_remote_client_config(home: Path, client_root: Path, port: int) -> dict:
    client_root.mkdir(parents=True, exist_ok=True)
    token_file = client_root / "token"
    token = "test-minimax-remote-token-value"
    token_file.write_text(token, encoding="utf-8")
    remote_server.write_server_config(
        home,
        "minimax-code",
        listen="127.0.0.1",
        port=port,
        token_sha256=hashlib.sha256(token.encode("utf-8")).hexdigest(),
    )
    config_file = client_root / "client.json"
    config_file.write_text(
        json.dumps(
            {
                "url": f"http://127.0.0.1:{port}",
                "host": "minimax-code",
                "token_file": str(token_file),
                "state_dir": str(client_root / "state"),
            }
        ),
        encoding="utf-8",
    )
    return remote_client.load_client_config(config_file)


def test_minimax_remote_install_and_uninstall_refusal(minimax_store, tmp_path):
    _root, [home, _other] = minimax_store
    client_root = tmp_path / "remote client 中文"
    plugin_dir = client_root / "plugins" / "scope-recall"
    client_cfg = _make_remote_client_config(home, client_root, 18791)

    written = install_remote.install(client_cfg, plugin_dir)
    assert written["written"]
    manifest = json.loads((plugin_dir / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["displayName"] == "Scope Recall"
    assert "mcpServers" not in manifest
    mcp_servers = json.loads((plugin_dir / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"]
    assert list(mcp_servers) == ["scope_recall"]
    hooks = json.loads((plugin_dir / "hooks" / "hooks.json").read_text(encoding="utf-8"))["hooks"]
    assert set(hooks) == set(install_minimax_code.HOOK_TIMEOUTS)
    for _event, entries in hooks.items():
        handler = entries[0]["hooks"][0]
        assert isinstance(handler["args"], list) and "--config" in handler["args"]
        assert 1 <= handler["timeout"] <= 10
    with pytest.raises(remote_client.RemoteClientError, match="uninstall this remote plugin"):
        install_remote.install(client_cfg, plugin_dir, remove=True)


def test_minimax_remote_hook_round_trip(minimax_store, tmp_path):
    root, [home, _other] = minimax_store
    client_root = tmp_path / "remote hook 中文"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client_cfg = _make_remote_client_config(home, client_root, port)

    srv_cfg = remote_server.load_server_config(home, "minimax-code")
    server = uvicorn.Server(
        uvicorn.Config(remote_server.build_app(srv_cfg), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    try:
        session_1 = "mm-remote-1"
        t_prompt = _iso_now()
        record_1 = _compatible_path(client_root / "transcripts", session_1)
        record_1.parent.mkdir(parents=True, exist_ok=True)
        wrapped = (
            "PTC is enabled for this turn. Use run_code with await tools.<name>(args) "
            "for eligible ordinary tools and explicitly return a JSON result. "
            "Keep the visible control tools as direct calls. Do not call run_code from inside run_code.\n\n"
            "<system-reminder>PRIVATE-CLIENT-REMINDER</system-reminder>\n"
            "<plugin-hook-context>PRIOR-REMOTE-INJECTION</plugin-hook-context>\n\n"
            f"{SECRET_FACT}"
        )
        record_1.write_text(
            json.dumps(_row(session_1, 0, role="user", content=[{"type": "text", "text": wrapped}], timestamp=t_prompt))
            + "\n",
            encoding="utf-8",
        )
        # Client strips PTC preamble, <system-reminder>, and <plugin-hook-context> BEFORE building wire payload.
        part = _record_part(client_cfg, {"session_id": session_1, "transcript_path": str(record_1)})
        assert part is not None
        wire_dump = json.dumps(part[0], ensure_ascii=False)
        assert "PTC is enabled for this turn." not in wire_dump
        assert "PRIVATE-CLIENT-REMINDER" not in wire_dump
        assert "PRIOR-REMOTE-INJECTION" not in wire_dump
        assert SECRET_FACT in wire_dump

        enriched = _with_context_since({"session_id": session_1, "transcript_path": str(record_1)}, host="minimax-code")
        assert enriched[IN_CONTEXT_FIELD] == t_prompt

        remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": session_1,
                    "prompt_id": "remote-turn-1",
                    "transcript_path": str(record_1),
                    "cwd": str(client_root),
                    "prompt": SECRET_FACT,
                }
            ).encode("utf-8"),
        )
        record_1.write_text(
            record_1.read_text(encoding="utf-8")
            + json.dumps(
                _row(
                    session_1,
                    1,
                    role="assistant",
                    content=[{"type": "text", "text": "Remote assistant reconciliation line."}],
                    timestamp=_iso_now(0.5),
                )
            )
            + "\n",
            encoding="utf-8",
        )
        remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "Stop",
                    "session_id": session_1,
                    "prompt_id": "remote-turn-1",
                    "transcript_path": str(record_1),
                    "cwd": str(client_root),
                    "last_assistant_message": "Done.",
                }
            ).encode("utf-8"),
        )
        assert (
            remote_client.run_hook(
                client_cfg,
                json.dumps(
                    {
                        "hook_event_name": "SessionEnd",
                        "session_id": session_1,
                        "transcript_path": str(record_1),
                        "cwd": str(client_root),
                        "reason": "exit",
                    }
                ).encode("utf-8"),
            )
            == {}
        )

        stored_texts = [content for _role, content, _origin in _stored_rows(root)]
        assert stored_texts.count(SECRET_FACT) == 1
        assert "Remote assistant reconciliation line." in stored_texts
        assert not any("PRIVATE-CLIENT-REMINDER" in text for text in stored_texts)
        assert not any("PRIOR-REMOTE-INJECTION" in text for text in stored_texts)

        recalled = remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "mm-remote-2",
                    "prompt_id": "remote-turn-2",
                    "cwd": str(client_root),
                    "prompt": "What is the minimax deployment codename?",
                }
            ).encode("utf-8"),
        )
        assert "SILVER-PINE-42" in recalled.get("hookSpecificOutput", {}).get("additionalContext", "")
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_minimax_end_to_end_setup_plan_and_apply(tmp_path, monkeypatch):
    """Run real scope-recall setup --host minimax-code through plan, preflight, apply, and verify."""
    user = tmp_path / "TEST-minimax-setup-user"
    user.mkdir()
    minimax_home = user / ".minimax"
    minimax_home.mkdir()
    project = tmp_path / "TEST-project"
    project.mkdir()
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.setenv(name, str(user))
    monkeypatch.setenv("MINIMAX_DATA_DIR", str(minimax_home))

    args = setup_parser().parse_args(
        [
            "--host",
            "minimax-code",
            "--project",
            str(project),
            "--worker",
            "manual",
            "--test-mode",
            "--yes",
        ]
    )
    plan = build_plan(args)
    assert not plan.blockers, plan.blockers
    assert len(plan.hosts) == 1 and plan.hosts[0]["host"] == "minimax-code"
    assert Path(plan.hosts[0]["target"]) == minimax_home / "plugins" / "scope-recall"

    outcome = apply_setup(plan)
    assert outcome["status"] == "ready", outcome
    assert outcome["state"] == "原文检索可用"
    assert outcome["hosts"][0]["verification"]["cross_session_recall"]
    assert (minimax_home / "plugins" / "scope-recall" / ".claude-plugin" / "plugin.json").is_file()
    assert (minimax_home / "plugins" / "scope-recall" / "hooks" / "hooks.json").is_file()
    assert (minimax_home / "plugins" / "scope-recall" / ".mcp.json").is_file()
    assert (minimax_home / "scope-recall" / "attachment.json").is_file()


def test_minimax_doctor_flags_historical_ptc_and_thinking_leaks(minimax_store):
    """Doctor catches legacy MiniMax Code rows carrying PTC preambles or serialized thinking blocks."""
    root, [home, _other] = minimax_store
    with closing(CodexHookHandler.from_home(str(home), "minimax-code")) as handler:
        handler.handle_payload(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "mm-doc",
                "prompt_id": "doc-turn-clean",
                "cwd": str(home),
                "prompt": "Clean baseline message.",
            }
        )
        handler.handle_payload(
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "mm-doc",
                "prompt_id": "doc-turn-leak",
                "cwd": str(home),
                "prompt": "Placeholder user prompt to rewrite with legacy PTC preamble.",
            }
        )
        handler.handle_payload(
            {
                "hook_event_name": "Stop",
                "session_id": "mm-doc",
                "prompt_id": "doc-turn-leak",
                "cwd": str(home),
                "last_assistant_message": "Placeholder assistant reply to rewrite with legacy thinking block.",
            }
        )
    ptc_leaked = (
        "PTC is enabled for this turn. Use run_code with await tools.<name>(args) "
        "for eligible ordinary tools and explicitly return a JSON result. "
        "Keep the visible control tools as direct calls. Do not call run_code from inside run_code.\n\n"
        "Hello"
    )
    thinking_leaked = "Visible reply first\n" + json.dumps({"type": "toolCall", "id": "c1", "name": "read"})
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        db.execute(
            "UPDATE source_events SET content = ? WHERE origin = 'human_direct' AND content LIKE 'Placeholder user%'",
            (ptc_leaked,),
        )
        db.execute(
            "UPDATE source_events SET content = ? "
            "WHERE origin = 'assistant_visible' AND content LIKE 'Placeholder assistant%'",
            (thinking_leaked,),
        )
        db.commit()

    report = run_doctor(host="minimax-code", instance_root=home)
    assert "owner_words_with_client_reminder" in report.capability_gaps
    owner_check = next(check for check in report.checks if check["name"] == "owner_words")
    assert owner_check["result"] == "client_reminders"
    assert owner_check["detail"].startswith("2:")


def test_minimax_remote_offline_spool_flushes_prompt_and_record_after_transcript_deleted(minimax_store, tmp_path):
    """Offline hooks spool locally (redacting <private>) and flush even after the temp transcript vanishes."""
    root, [home, _other] = minimax_store
    client_root = tmp_path / "offline-minimax"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client_cfg = _make_remote_client_config(home, client_root, port)

    session = "mm-offline-1"
    record = _compatible_path(client_root / "transcripts", session)
    record.parent.mkdir(parents=True, exist_ok=True)
    offline_fact = "TEST offline codename is COPPER-BROOK-77."
    record.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                _row(
                    session,
                    0,
                    role="user",
                    content=[{"type": "text", "text": f"{offline_fact} <private>DO-NOT-SPOOL</private>"}],
                    timestamp=_iso_now(),
                ),
                _row(
                    session,
                    1,
                    role="assistant",
                    content=[
                        {"type": "text", "text": json.dumps({"type": "thinking", "thinking": "HIDDEN-THOUGHT"})},
                        {"type": "text", "text": "Intermediate offline note: COPPER-BROOK-77."},
                    ],
                    timestamp=_iso_now(0.5),
                ),
                _row(
                    session,
                    2,
                    role="assistant",
                    content=[{"type": "text", "text": "Saved COPPER-BROOK-77 offline."}],
                    timestamp=_iso_now(1.0),
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Server is NOT running yet: hooks fail open and spool locally without plaintext <private> spans.
    assert (
        remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": session,
                    "prompt_id": "off-turn-1",
                    "transcript_path": str(record),
                    "cwd": str(client_root),
                    "prompt": f"{offline_fact} <private>DO-NOT-SPOOL</private>",
                }
            ).encode("utf-8"),
        )
        == {}
    )
    assert (
        remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "Stop",
                    "session_id": session,
                    "prompt_id": "off-turn-1",
                    "transcript_path": str(record),
                    "cwd": str(client_root),
                    "last_assistant_message": "Saved COPPER-BROOK-77 offline.",
                }
            ).encode("utf-8"),
        )
        == {}
    )

    spool_files = sorted((client_cfg["state_dir"] / "spool").glob("*.json"))
    assert len(spool_files) == 2
    spool_blob = "\n".join(path.read_text(encoding="utf-8") for path in spool_files)
    assert "DO-NOT-SPOOL" not in spool_blob
    assert "HIDDEN-THOUGHT" not in spool_blob
    assert "Intermediate offline note: COPPER-BROOK-77." in spool_blob

    # Simulate MiniMax Code deleting the temporary .compatible.jsonl after SessionEnd before server returns.
    record.unlink()

    srv_cfg = remote_server.load_server_config(home, "minimax-code")
    server = uvicorn.Server(
        uvicorn.Config(remote_server.build_app(srv_cfg), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    try:
        sent = remote_client.flush_spool(client_cfg)
        assert sent == 2
        assert not list((client_cfg["state_dir"] / "spool").glob("*.json"))
        stored = [content for _role, content, _origin in _stored_rows(root)]
        assert any(offline_fact in text for text in stored)
        assert "Intermediate offline note: COPPER-BROOK-77." in stored
        assert stored.count("Saved COPPER-BROOK-77 offline.") == 1
        assert not any("DO-NOT-SPOOL" in text for text in stored)
        assert not any("HIDDEN-THOUGHT" in text for text in stored)
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def test_minimax_transcript_edge_cases_and_sessionless_system_opener(tmp_path):
    """Cover sessionless system opener, leading blank text before PTC, extra non-text blocks, and symlink checks."""
    session_id = "mvs_edge_cases_01"
    record = _compatible_path(tmp_path, session_id)
    rows = [
        {
            "uuid": "edge-0-sys",
            "parentUuid": None,
            "timestamp": "2026-12-05T01:00:00.000Z",
            "type": "system",
            "subtype": "plugin_hook_context",
            "message": {"role": "user", "content": [{"type": "text", "text": "hook context"}]},
        },
        _row(
            session_id,
            1,
            role="user",
            content=[
                {"type": "text", "text": "   "},
                {
                    "type": "text",
                    "text": (
                        "PTC is enabled for this turn. Use run_code with await tools.<name>(args) "
                        "for eligible ordinary tools and explicitly return a JSON result. "
                        "Keep the visible control tools as direct calls. Do not call run_code from inside run_code.\n\n"
                        "Real user question after blank block."
                    ),
                },
            ],
            timestamp="2026-12-05T01:01:00.000Z",
        ),
        _row(
            session_id,
            2,
            role="assistant",
            content=[
                {"type": "text", "text": json.dumps({"type": "redacted_thinking", "data": "enc"})},
                {"type": "text", "text": json.dumps({"type": "reasoning", "text": "internal"})},
                {"type": "text", "text": json.dumps({"type": "toolCall", "id": "t1", "name": "ls"})},
                {"type": "text", "text": json.dumps({"type": "tool_use", "id": "t2", "name": "read"})},
                {"type": "text", "text": json.dumps({"type": "tool_result", "tool_use_id": "t2", "content": "x"})},
                {"type": "text", "text": "Clean visible answer."},
            ],
            timestamp="2026-12-05T01:01:05.000Z",
        ),
        _row(
            session_id,
            3,
            role="user",
            content="meta row",
            timestamp="2026-12-05T01:01:06.000Z",
            extra={"isMeta": True},
        ),
        _row(
            session_id,
            4,
            role="user",
            content="compact summary",
            timestamp="2026-12-05T01:01:07.000Z",
            extra={"isCompactSummary": True},
        ),
        _row(
            session_id,
            5,
            role="assistant",
            content="api error",
            timestamp="2026-12-05T01:01:08.000Z",
            extra={"isApiErrorMessage": True},
        ),
        {
            "uuid": "edge-6-synth",
            "sessionId": session_id,
            "timestamp": "2026-12-05T01:01:09.000Z",
            "type": "assistant",
            "message": {"role": "assistant", "model": "<synthetic>", "content": "synthetic notice"},
        },
    ]
    # First verify sessionless leading system row is skipped in favor of the first verified main-session opener.
    record.write_text("\n".join(json.dumps(item) for item in rows[:3]) + "\n", encoding="utf-8")
    assert (
        transcript.context_since(record, record_format="minimax-code", session_id=session_id) == "2026-12-05T01:01:00Z"
    )
    assert transcript.context_since(record, record_format="minimax-code", session_id="other-session") is None

    # Full file including isMeta, isCompactSummary, isApiErrorMessage, and synthetic rows:
    # read() ignores all four while context_since() advances to the isCompactSummary marker.
    record.write_text("\n".join(json.dumps(item) for item in rows) + "\n", encoding="utf-8")
    page = transcript.read(record, 0, rows=transcript.minimax_code_said, session_id=session_id)
    visible = [(entry.role, entry.text) for _end, entry in page if entry is not None]
    assert visible == [
        ("user", "Real user question after blank block."),
        ("assistant", "Clean visible answer."),
    ]
    assert (
        transcript.context_since(record, record_format="minimax-code", session_id=session_id) == "2026-12-05T01:01:07Z"
    )

    target = tmp_path / "other.compatible.jsonl"
    target.write_text("{}\n", encoding="utf-8")
    link = _compatible_path(tmp_path / "links", session_id)
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target)
    except OSError:
        pass
    else:
        assert transcript.minimax_code_record_path(str(link), session_id) is None


def test_minimax_remote_spool_incremental_staging_byte_cap_and_partial_through(minimax_store, tmp_path, monkeypatch):
    """Verify incremental offline staging, byte cap eviction, Codex isolation, and SessionEnd partial-tail retention."""
    _root, [home, _other] = minimax_store
    client_root = tmp_path / "spool-adv"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client_cfg = _make_remote_client_config(home, client_root, port)

    # Idempotent install_remote second call writes nothing.
    plugin_dir = client_root / "plugin"
    first = install_remote.install(client_cfg, plugin_dir)
    second = install_remote.install(client_cfg, plugin_dir)
    assert first["written"] and second["written"] == []
    assert "codex" not in host_registry.REMOTE_SPOOL_RECORD_HOSTS
    assert "minimax-code" in host_registry.REMOTE_SPOOL_RECORD_HOSTS

    # Multi-turn offline spool advances cursor incrementally across RECORD_READ_BYTES without duplicating turns.
    session = "mm-incremental-1"
    record = _compatible_path(client_root / "transcripts", session)
    record.parent.mkdir(parents=True, exist_ok=True)
    turn1 = [
        _row(session, 0, role="user", content="Offline turn 1 alpha.", timestamp=_iso_now()),
        _row(session, 1, role="assistant", content="Reply 1 alpha.", timestamp=_iso_now(0.2)),
    ]
    record.write_text("\n".join(json.dumps(r) for r in turn1) + "\n", encoding="utf-8")
    monkeypatch.setattr(remote_hook_input, "RECORD_READ_BYTES", len(record.read_bytes()) + 64)
    assert (
        remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "Stop",
                    "session_id": session,
                    "prompt_id": "inc-1",
                    "transcript_path": str(record),
                    "cwd": str(client_root),
                    "last_assistant_message": "Reply 1 alpha.",
                }
            ).encode("utf-8"),
        )
        == {}
    )
    turn2 = [
        _row(session, 2, role="user", content="Offline turn 2 beta.", timestamp=_iso_now(0.4)),
        _row(session, 3, role="assistant", content="Reply 2 beta.", timestamp=_iso_now(0.6)),
    ]
    record.write_text(
        record.read_text(encoding="utf-8") + "\n".join(json.dumps(r) for r in turn2) + "\n", encoding="utf-8"
    )
    assert (
        remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "Stop",
                    "session_id": session,
                    "prompt_id": "inc-2",
                    "transcript_path": str(record),
                    "cwd": str(client_root),
                    "last_assistant_message": "Reply 2 beta.",
                }
            ).encode("utf-8"),
        )
        == {}
    )
    spool_files = sorted((client_cfg["state_dir"] / "spool").glob("*.json"))
    assert len(spool_files) == 2
    first_spool = json.loads(spool_files[0].read_text(encoding="utf-8"))
    second_spool = json.loads(spool_files[1].read_text(encoding="utf-8"))
    assert second_spool["record"]["start"] == first_spool["record"]["lines"][-1][0]
    assert "Offline turn 1 alpha." not in json.dumps(second_spool)
    assert "Offline turn 2 beta." in json.dumps(second_spool)

    # SPOOL_MAX_BYTES drops oldest spool files when total size exceeds the cap.
    monkeypatch.setattr(remote_client, "SPOOL_MAX_BYTES", len(spool_files[1].read_bytes()) + 512)
    remote_client._spool(client_cfg, {"hook_event_name": "UserPromptSubmit", "prompt": "newest"}, _iso_now(0.8))
    kept_after_cap = sorted((client_cfg["state_dir"] / "spool").glob("*.json"))
    assert len(kept_after_cap) == 2 and spool_files[0] not in kept_after_cap
    assert "newest" in kept_after_cap[-1].read_text(encoding="utf-8")
    for item in kept_after_cap:
        item.unlink()
    (client_cfg["state_dir"] / "server-away").unlink(missing_ok=True)

    # SessionEnd partial through trims confirmed lines and keeps unacknowledged tail lines in spool.
    session_partial = "mm-partial-end"
    partial_record = _compatible_path(client_root / "transcripts", session_partial)
    p_rows = [
        _row(session_partial, 0, role="user", content="Partial line A.", timestamp=_iso_now()),
        _row(session_partial, 1, role="assistant", content="Partial line B.", timestamp=_iso_now(0.2)),
        _row(session_partial, 2, role="assistant", content="Partial line C.", timestamp=_iso_now(0.4)),
    ]
    partial_record.write_text("\n".join(json.dumps(r) for r in p_rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(remote_hook_input, "RECORD_READ_BYTES", 2 * 1024 * 1024)
    monkeypatch.setattr(remote_client, "SPOOL_MAX_BYTES", 32 * 1024 * 1024)
    monkeypatch.setattr(remote_client, "_start_flush", lambda _cfg: None)
    monkeypatch.setattr(
        remote_client,
        "_post",
        lambda _cfg, body, _timeout, **_kw: {"result": {}, "through": body["record"]["lines"][0][0], "retry": False},
    )
    remote_client.run_hook(
        client_cfg,
        json.dumps(
            {
                "hook_event_name": "SessionEnd",
                "session_id": session_partial,
                "transcript_path": str(partial_record),
                "cwd": str(client_root),
            }
        ).encode("utf-8"),
    )
    remaining_files = list((client_cfg["state_dir"] / "spool").glob("*.json"))
    assert len(remaining_files) == 1
    trimmed = json.loads(remaining_files[0].read_text(encoding="utf-8"))
    assert [said["text"] for _end, said in trimmed["record"]["lines"] if said is not None] == [
        "Partial line B.",
        "Partial line C.",
    ]


def test_minimax_remote_spool_private_filter_and_direct_commands(minimax_store, tmp_path, monkeypatch):
    """Verify mixed-privacy flush keeps public lines, cached private blocks offline spool, and pause/resume."""
    _root, [home, _other] = minimax_store
    client_root = tmp_path / "priv-minimax"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client_cfg = _make_remote_client_config(home, client_root, port)

    t_ok, t_priv, t_end = "2026-12-05T02:00:00Z", "2026-12-05T02:01:00Z", "2026-12-05T02:02:00Z"
    client_cfg["state_dir"].mkdir(parents=True, exist_ok=True)
    (client_cfg["state_dir"] / "private-rules.json").write_text('{"private_rules": true}', encoding="utf-8")
    mixed_item = client_cfg["state_dir"] / "spool" / "00000000000000000001-1-000000.json"
    mixed_item.parent.mkdir(parents=True, exist_ok=True)
    mixed_item.write_text(
        json.dumps(
            {
                "payload": {"hook_event_name": "Stop", "session_id": "mm-mix", "cwd": str(client_root)},
                "observed_at": t_end,
                "clock": None,
                "record": {
                    "start": 0,
                    "lines": [
                        [10, {"id": "u1", "role": "user", "text": "Public line", "occurred_at": t_ok}],
                        [20, {"id": "u2", "role": "user", "text": "Private line", "occurred_at": t_priv}],
                        [30, {"id": "a1", "role": "assistant", "text": "Public reply", "occurred_at": t_end}],
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    flushed_bodies: list[dict] = []
    with monkeypatch.context() as mp:
        mp.setattr(
            remote_client,
            "_private_check",
            lambda _cfg, _body, _t: {
                "private_rules": True,
                "mode": "none",
                "capture_blocked": True,
                "recall_blocked": False,
                "event_decisions": {t_ok: False, t_priv: True, t_end: False},
                "full_event_decisions": {t_ok: False, t_priv: False, t_end: False},
            },
        )
        mp.setattr(
            remote_client,
            "_post",
            lambda _cfg, body, _timeout, **_kw: (
                flushed_bodies.append(body) or {"result": {}, "through": 30, "retry": False}
            ),
        )
        assert remote_client.flush_spool(client_cfg) == 1
    assert len(flushed_bodies) == 1
    assert [said["text"] if said is not None else None for _end, said in flushed_bodies[0]["record"]["lines"]] == [
        "Public line",
        None,
        "Public reply",
    ]

    # Offline hook with cached private rules must never write to spool.
    (client_cfg["state_dir"] / "server-away").write_text("away", encoding="utf-8")
    assert (
        remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "mm-priv-off",
                    "prompt_id": "po-1",
                    "cwd": str(client_root),
                    "prompt": "Must not spool when private rules are cached offline.",
                }
            ).encode("utf-8"),
        )
        == {}
    )
    assert not list((client_cfg["state_dir"] / "spool").glob("*.json"))
    (client_cfg["state_dir"] / "server-away").unlink(missing_ok=True)
    (client_cfg["state_dir"] / "private-rules.json").unlink(missing_ok=True)

    # Live direct owner command round-trip: scope-recall pause / resume.
    srv_cfg = remote_server.load_server_config(home, "minimax-code")
    server = uvicorn.Server(
        uvicorn.Config(remote_server.build_app(srv_cfg), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    try:
        pause_out = remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "mm-cmd-1",
                    "prompt_id": "cmd-1",
                    "cwd": str(client_root),
                    "prompt": "scope-recall pause",
                }
            ).encode("utf-8"),
        )
        assert pause_out.get("decision") == "block"
        resume_out = remote_client.run_hook(
            client_cfg,
            json.dumps(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "mm-cmd-1",
                    "prompt_id": "cmd-2",
                    "cwd": str(client_root),
                    "prompt": "scope-recall resume",
                }
            ).encode("utf-8"),
        )
        assert resume_out.get("decision") == "block"
    finally:
        server.should_exit = True
        thread.join(timeout=10)
