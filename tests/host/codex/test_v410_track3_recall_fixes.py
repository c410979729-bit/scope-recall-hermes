"""End-to-end host and security regression tests for client hooks, briefing, credentials, and explicit recall."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
from scope_recall.adapters.clients import local_endpoint, store_service
from scope_recall.adapters.clients.config import load_shared_client
from scope_recall.adapters.clients.handler import CodexHookHandler
from scope_recall.adapters.clients.hook_answer import HookDiagnostics
from scope_recall.adapters.clients.mcp_server import EXPLICIT_RECALL_SECONDS, CodexMCPServer
from scope_recall.adapters.clients.prompt_recall import PromptRecall
from scope_recall.adapters.hermes import ScopeRecallHermesAdapter, install_hermes_scope_recall, tool_surface
from scope_recall.adapters.hermes.shared_entries import attach_shared_record
from scope_recall.adapters.installation_receipt import RECEIPT_FILENAME, RECEIPT_SCHEMA, receipt_digest
from scope_recall.core import private
from scope_recall.core.management import MemoryManagement
from scope_recall.core.restore import InstallationMaintenance
from scope_recall.core.session_brief import rebuild_scope
from scope_recall.runtime.scheduling import copy_task_name, installation_copy_id

from tests.contract.test_claims import draft
from tests.host.codex.conftest import install_codex_scope_recall
from tests.host.codex.test_shared_client import _codex_client, client_entry_record, store  # noqa: F401
from tests.v11_support import source_event


def test_prompt_headroom_is_continuous_monotonic_and_preserves_6s_recall(tmp_path: Path, monkeypatch) -> None:
    """Processing allowance grows monotonically across tiers while keeping 400 ms for 6 s confirmation."""
    project = tmp_path / "project"
    project.mkdir()
    config, core = install_codex_scope_recall(tmp_path / "install", project_root=project)
    mono = [100.0]
    clock = SimpleNamespace(monotonic=lambda: mono[0], utc_now=lambda: "2026-09-24T20:00:00Z")
    hook = CodexHookHandler(config, core=core, clock=clock)
    audience = hook.audience_of({"cwd": str(project)})
    seen: list[tuple[float, float]] = []
    monkeypatch.setattr(hook.events, "_prompt", lambda _s, _a, _p, proc: seen.append((proc - mono[0], proc)) or {})

    budgets = [0.4, 0.6, 0.601, 1.0, 1.25, 1.999, 2.0, 2.499, 2.5, 2.501, 3.0, 4.0, 5.0, 6.0]
    for b in budgets:
        hook.events.prompt("TEST-monotonic", audience, {}, mono[0] + b)
    processing_windows = [pair[0] for pair in seen]
    assert processing_windows == sorted(processing_windows)
    assert round(6.0 - seen[-1][0], 4) == 0.4

    hook2 = CodexHookHandler(config, core=core, clock=clock)
    hook2._prompt_budget = 6.0
    seed_ctx = hook2.context(audience, "TEST-seed", "human_direct")
    core.record_event(
        seed_ctx,
        source_event(content="TEST Polaris deployment port is 9443.", source_event_key="TEST-polaris-seed"),
        scope_id=config.audience_scopes["project"],
    )
    real_prompt = hook2.events._prompt
    real_confirm = core.confirm_session_brief

    def near_ceiling_prompt(session_id, aud, payload, processing):
        out = real_prompt(session_id, aud, payload, processing)
        mono[0] = max(mono[0], processing - 0.02)
        return out

    def slow_confirm(context, prepared, *, remaining_seconds=None):
        mono[0] += 0.31
        left = None if remaining_seconds is None else max(0.0, remaining_seconds - 0.31)
        return real_confirm(context, prepared, remaining_seconds=left)

    monkeypatch.setattr(hook2.events, "_prompt", near_ceiling_prompt)
    monkeypatch.setattr(core, "confirm_session_brief", slow_confirm)
    out = hook2.handle_payload(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "TEST-live-6s",
            "turn_id": "turn-1",
            "cwd": str(project),
            "prompt": "Polaris deployment port",
        }
    )
    assert "9443" in out.get("hookSpecificOutput", {}).get("additionalContext", "")
    assert hook2.diagnostics.delivery_reason == "brief_delivered"


def test_choose_after_fallback_respects_active_empty_verdict_in_both_orders() -> None:
    """An active model gatekeeper empty verdict cannot be overridden by ungated text from either side."""
    hook = SimpleNamespace(diagnostics=HookDiagnostics(), resident_outcome=None, note=lambda *_a, **_k: None)
    prompt = PromptRecall(hook)

    # Case 1: Resident returned lexical-only text without an active gatekeeper; local gated recall decided empty.
    server_ungated = (
        PromptRecall._notice("TEST-ungated-resident-lexical"),
        {"recall_vectors": False, "recall_vector_gap": "vector_unavailable", "gate_decided_empty": False},
    )
    hook.diagnostics.recall_vectors = True
    hook.diagnostics.gate_decided_empty = True
    hook.diagnostics.gatekeeper_backend = "local_onnx"
    assert prompt._choose_after_fallback(server_ungated, {}, None) == {}

    # Case 2: Resident actively gated empty; local ungated fallback produced text.
    hook.diagnostics = HookDiagnostics(recall_vectors=False, gate_decided_empty=False, gatekeeper_backend=None)
    server_gated_empty = (
        {},
        {"recall_vectors": True, "gate_decided_empty": True, "gatekeeper_backend": "local_onnx"},
    )
    assert prompt._choose_after_fallback(server_gated_empty, PromptRecall._notice("TEST-ungated-own"), None) == {}
    assert hook.diagnostics.gate_decided_empty is True
    assert hook.diagnostics.gatekeeper_backend == "local_onnx"


def _seed_claim(core, ctx, scope_id: str, raw: str, *, key: str, **claim_fields):
    now = core.clock.utc_now()
    event = source_event(
        source_event_key=key,
        source_revision=1,
        origin="human_direct",
        role="user",
        content=raw,
        occurred_at=now,
        recorded_at=now,
        time_precision="instant",
    )
    saved = core.record_event(ctx, event, scope_id=scope_id, remaining_seconds=10)
    src = core.source(ctx, saved.event_refs[0].ref, 1)
    prop = draft(src, **claim_fields)
    refs = [f"{src.ref}@{src.revision}"]
    return core.records.accept_claim_proposals(
        ctx,
        {
            "protocol_version": "1.1",
            "source_refs": refs,
            "claim_proposals": [prop],
            "resume_proposals": [],
            "reference_proposals": [],
        },
        scope_id=scope_id,
        remaining_seconds=10,
    ).items[0]


@pytest.mark.parametrize("host", ["codex", "claude-code"])
def test_session_start_deduplicates_real_instruction_files_and_fences_unverified_or_private(
    store, tmp_path: Path, host: str, monkeypatch
) -> None:
    """SessionStart strips AGENTS.md/CLAUDE.md rule echoes end-to-end while preserving distinct project decisions."""
    root, _homes, claude_home, capture_scope = store
    project = tmp_path / f"TEST-proj-{host}"
    project.mkdir()
    if host == "codex":
        home = _codex_client(root, tmp_path)
        native_home = tmp_path / "native-codex-home"
        native_home.mkdir()
        monkeypatch.setenv("CODEX_HOME", str(native_home))
        instr_file = native_home / "AGENTS.md"
    else:
        home = claude_home
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(home))
        instr_file = project / "CLAUDE.md"

    hook = CodexHookHandler.from_home(str(home), host)
    try:
        audience = hook.audience_of({"cwd": str(project)})
        hook.bind_project_root({"cwd": str(project)}, audience)
        writer_ctx = hook.context(audience, "TEST-seed-session", "human_direct")
        assert writer_ctx.project_id is None and writer_ctx.project_root is not None

        rule = "Shared repositories must preserve pushed Git tags."
        echo_claim = _seed_claim(
            hook.core,
            writer_ctx,
            capture_scope,
            rule,
            key=f"TEST-echo-{host}",
            value="pushed Git tags.",
            subject="Shared repositories",
            predicate="must preserve",
            kind="constraint",
            statement_kind="assertion",
            valid_from=None,
        )
        keep_claim = _seed_claim(
            hook.core,
            writer_ctx,
            capture_scope,
            "Orchard staging API listens on port 9480.",
            key=f"TEST-keep-{host}",
            value="9480",
            subject="Orchard staging API",
            predicate="port",
            kind="decision",
        )
        unpinned = _seed_claim(
            hook.core,
            writer_ctx,
            capture_scope,
            "Orchard staging worker listens on port 9481.",
            key=f"TEST-unpinned-{host}",
            value="9481",
            subject="Orchard staging worker",
            predicate="port",
            kind="decision",
        )
        owner = MemoryManagement(
            hook.core, InstallationMaintenance(replace(writer_ctx, allowed_scope_ids=writer_ctx.binding.scope_ids))
        )
        owner.importance(echo_claim.ref, expected_revision=echo_claim.revision, importance=5, pinned=True)
        owner.importance(keep_claim.ref, expected_revision=keep_claim.revision, importance=4, pinned=True)
        owner.importance(unpinned.ref, expected_revision=unpinned.revision, importance=5, pinned=False)
        with hook.core.storage.write(writer_ctx) as tx:
            rebuild_scope(tx, capture_scope, hook.core.clock.utc_now())

        def session_start(session_id: str) -> str:
            """Read a fresh session's opening context for the same unbound directory."""
            reply = hook.handle_payload(
                {
                    "hook_event_name": "SessionStart",
                    "session_id": session_id,
                    "cwd": str(project),
                    "source": "startup",
                }
            )
            return reply["hookSpecificOutput"]["additionalContext"]

        without_instructions = session_start("TEST-no-instructions-start")
        assert echo_claim.ref in without_instructions and "pushed Git tags" in without_instructions
        assert keep_claim.ref in without_instructions and "9480" in without_instructions
        assert unpinned.ref not in without_instructions and "9481" not in without_instructions

        # Plain bullet text matches the pinned claim's exact normalized statement under host_memory_duplicate.
        instr_file.write_text(f"- {rule}\n", encoding="utf-8")
        old = time.time() - 120
        os.utime(instr_file, (old, old))
        text = session_start("TEST-live-start")
        assert keep_claim.ref in text and "9480" in text
        assert echo_claim.ref not in text and "pushed Git tags" not in text
        assert unpinned.ref not in text and "9481" not in text

        # Unverified cwd must never read project CLAUDE.md/AGENTS.md.
        monkeypatch.setattr(
            "scope_recall.adapters.clients.handler.read_host_instruction_entries",
            lambda *_a, **_k: pytest.fail("must not read host instructions for unverified or private session"),
        )
        hook.handle_payload(
            {
                "hook_event_name": "SessionStart",
                "session_id": "TEST-unverified-start",
                "cwd": str(project),
                "project_unverified": True,
            }
        )

        # Full privacy mode must skip host instruction reads before touching disk and withhold memory items.
        priv_ctx = hook.context(audience, "TEST-private-start", "human_direct")
        private.open_interval(
            hook.core.storage, hook.core.clock, priv_ctx, target="session", session=priv_ctx.session_id
        )
        priv_reply = hook.handle_payload(
            {"hook_event_name": "SessionStart", "session_id": "TEST-private-start", "cwd": str(project)}
        )
        priv_text = priv_reply["hookSpecificOutput"]["additionalContext"]
        assert "private mode is on" in priv_text
        assert keep_claim.ref not in priv_text
    finally:
        hook.close()


def _signed_receipt(
    home: Path, *, installation_id: str, host: str, env_file: str, instance_root: Path | None = None
) -> dict:
    payload = {
        "schema_version": RECEIPT_SCHEMA,
        "installation_id": installation_id,
        "host": host,
        "instance_root": str(instance_root or home),
        "env_file": env_file,
    }
    payload["receipt_sha256"] = receipt_digest(payload)
    return payload


def test_store_service_isolates_shared_credentials_verifies_ownership_and_replaces_uncredentialed_resident(
    store, tmp_path: Path, monkeypatch
) -> None:
    """Shared libraries never borrow entry-private env files; standalone receipts and links are strictly verified."""
    root, _homes, claude_home, capture_scope = store
    other_home = tmp_path / "second-client"
    attach_shared_record(
        root,
        client_entry_record(
            host="workbuddy",
            home=other_home,
            entry_id="workbuddy-b",
            display_name="WorkBuddy B",
            attached_at="2026-09-24T20:00:00Z",
            allowed_scope_ids=[capture_scope],
            writable_scope_ids=[capture_scope],
            capture_scope_id=capture_scope,
        ),
        now="2026-09-24T20:00:00Z",
    )
    (claude_home / "scope-recall").mkdir(parents=True, exist_ok=True)
    (claude_home / "scope-recall" / "runtime-config.json").write_text(
        json.dumps({"resident_recall_minutes": 60}), encoding="utf-8"
    )
    config = load_shared_client(claude_home, "claude-code")
    binding = config.to_binding()
    local_endpoint.request_recall(claude_home, "claude-code")

    # Entry-private receipt and home .env MUST NOT be borrowed for the shared library resident.
    private_entry_env = tmp_path / "entry-a-private.env"
    private_entry_env.write_text("EMBED_KEY=from-entry-a\n", encoding="utf-8")
    (claude_home / ".env").write_text("EMBED_KEY=from-home-dotenv\n", encoding="utf-8")
    (claude_home / RECEIPT_FILENAME).write_text(
        json.dumps(
            _signed_receipt(
                claude_home,
                installation_id=binding.installation_id,
                host="claude-code",
                env_file=str(private_entry_env),
            )
        ),
        encoding="utf-8",
    )

    seen_env: list[Path | None] = []

    def spy_ensure(home, host, *, minutes, env_file=None, replace=False):
        seen_env.append(env_file)
        return "started"

    monkeypatch.setattr(store_service, "ensure_resident", spy_ensure)
    assert store_service.manage(binding) == "started"
    assert seen_env[-1] is None

    # Validated library runtime-autostart.json IS used for shared stores.
    shared_env = tmp_path / "library-operator.env"
    shared_env.write_text("EMBED_KEY=library\n", encoding="utf-8")
    copy_id = installation_copy_id(binding.data_directory, binding.installation_id)
    (binding.data_directory / "runtime-autostart.json").write_text(
        json.dumps(
            {
                "installation_id": binding.installation_id,
                "enabled": True,
                "copy_id": copy_id,
                "task_name": copy_task_name(copy_id),
                "env_file": str(shared_env),
            }
        ),
        encoding="utf-8",
    )
    assert store_service.manage(binding) == "started"
    assert seen_env[-1] == shared_env

    # Standalone local receipt validation: reject foreign installation_id, tampered digest, and link ancestors.
    local_home = tmp_path / "standalone-hermes"
    local_home.mkdir()
    local_binding = replace(binding, installation_kind="local", data_directory=local_home / "scope-recall")
    local_binding.data_directory.mkdir(parents=True, exist_ok=True)
    local_cfg = SimpleNamespace(home=local_home, host="hermes")
    valid_local_env = tmp_path / "local-valid.env"
    valid_local_env.write_text("EMBED_KEY=local\n", encoding="utf-8")

    # Foreign installation_id in receipt is ignored.
    (local_home / RECEIPT_FILENAME).write_text(
        json.dumps(
            _signed_receipt(local_home, installation_id="foreign-id", host="hermes", env_file=str(valid_local_env))
        ),
        encoding="utf-8",
    )
    assert store_service._resident_env_file(local_binding, local_cfg) is None

    # Link/junction ancestor on env_file is refused.
    link_parent = tmp_path / "env-junction"
    target_dir = tmp_path / "env-target"
    target_dir.mkdir()
    (target_dir / "linked.env").write_text("EMBED_KEY=1\n", encoding="utf-8")
    if os.name == "nt":
        import_module("_winapi").CreateJunction(str(target_dir), str(link_parent))
    else:
        link_parent.symlink_to(target_dir, target_is_directory=True)
    try:
        (local_home / RECEIPT_FILENAME).write_text(
            json.dumps(
                _signed_receipt(
                    local_home,
                    installation_id=local_binding.installation_id,
                    host="hermes",
                    env_file=str(link_parent / "linked.env"),
                )
            ),
            encoding="utf-8",
        )
        assert store_service._resident_env_file(local_binding, local_cfg) is None
    finally:
        if os.name == "nt":
            link_parent.rmdir()
        else:
            link_parent.unlink()

    # Valid signed receipt wins even if lower-priority autostart record is corrupt.
    (local_binding.data_directory / "runtime-autostart.json").write_text("{corrupt", encoding="utf-8")
    (local_home / RECEIPT_FILENAME).write_text(
        json.dumps(
            _signed_receipt(
                local_home,
                installation_id=local_binding.installation_id,
                host="hermes",
                env_file=str(valid_local_env),
            )
        ),
        encoding="utf-8",
    )
    assert store_service._resident_env_file(local_binding, local_cfg) == valid_local_env


def test_mcp_and_hermes_explicit_recall_share_single_8s_ceiling(tmp_path: Path, monkeypatch) -> None:
    """MCP uses 8.0 s, and Hermes shares one 8.0 s budget across resident delegation and core fallback."""
    assert EXPLICIT_RECALL_SECONDS == 8.0
    assert tool_surface.EXPLICIT_RECALL_SECONDS == 8.0

    project = tmp_path / "mcp-proj"
    project.mkdir()
    config, core = install_codex_scope_recall(tmp_path / "mcp-install", project_root=project)
    server = CodexMCPServer(config, workspace=project, core=core)
    tool = server.server._tool_manager.get_tool("recall")
    mcp_deadlines: list[float | None] = []
    real_mcp_recall = core.recall_packet
    monkeypatch.setattr(
        core,
        "recall_packet",
        lambda ctx, body, **kw: mcp_deadlines.append(kw.get("deadline_seconds")) or real_mcp_recall(ctx, body, **kw),
    )
    tool.fn(
        SimpleNamespace(request_context=SimpleNamespace(meta={})),
        protocol_version="1.1",
        query="q",
        mode="current",
        max_items=6,
    )
    assert mcp_deadlines == [8.0]

    mono = [100.0]
    clock = SimpleNamespace(
        utc_now=lambda: "2026-09-06T12:00:00Z",
        monotonic=lambda: mono[0],
        advance=lambda delta: mono.__setitem__(0, mono[0] + delta),
    )
    hermes_home = tmp_path / "TEST-hermes-home"
    hermes_home.mkdir()
    _binding, hcore = install_hermes_scope_recall(
        hermes_home,
        agent_id="TEST-agent",
        platform="cli",
        user_id="TEST-user",
        agent_workspace="TEST-workspace",
        test_mode=False,
        clock=clock,
    )
    provider = ScopeRecallHermesAdapter(core=hcore, clock=clock)
    provider.initialize(
        "TEST-session-1",
        hermes_home=str(hermes_home),
        platform="cli",
        agent_context="primary",
        agent_identity="TEST-agent",
        agent_workspace="TEST-workspace",
        user_id="TEST-user",
        parent_session_id="",
    )
    try:
        seen_resident: list[float] = []
        seen_fallback: list[float] = []
        real_hermes_recall = hcore.recall_packet

        def slow_failing_resident(_adapter, _identity, _context, _body, *, current_refs, budget_seconds, **_kw):
            seen_resident.append(budget_seconds)
            clock.advance(6.2)
            return None

        def spy_fallback(context, body, **kw):
            seen_fallback.append(kw["deadline_seconds"])
            return real_hermes_recall(context, body, **kw)

        monkeypatch.setattr(tool_surface, "resident_hermes_recall", slow_failing_resident)
        monkeypatch.setattr(hcore, "recall_packet", spy_fallback)
        reply = json.loads(
            provider.handle_tool_call(
                "recall",
                {
                    "protocol_version": "1.1",
                    "query": "TEST-shared-8s",
                    "mode": "current",
                    "max_items": 6,
                    "budget_tokens": 512,
                },
            )
        )
        assert reply["result"]["status"] == "no_match"
        assert seen_resident == [8.0]
        assert len(seen_fallback) == 1 and seen_fallback[0] == pytest.approx(1.8, abs=0.05)
    finally:
        provider.shutdown()
