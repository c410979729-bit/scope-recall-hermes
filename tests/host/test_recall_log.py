"""Real local hook calls enter the persistent core recall history."""

import pytest
from scope_recall.adapters.clients import CodexHookHandler, install_codex_scope_recall
from scope_recall.contracts import ContractError, TrustedContext
from scope_recall.core import session_injection
from scope_recall.core.management import MemoryManagement
from scope_recall.core.restore import InstallationMaintenance
from scope_recall.core.writer_lease import TruthWriterBusyError

from tests.host.codex.test_shared_client import _codex_client, _seed_shared_brief
from tests.host.codex.test_shared_client import store as shared_log_store


def _installation(tmp_path):
    project = tmp_path / "TEST-project"
    project.mkdir()
    config, core = install_codex_scope_recall(tmp_path / "TEST-home", project_root=project, test_mode=True)
    ctx = TrustedContext(config.to_binding(), "TEST-owner", config.to_binding().scope_ids, "host_generated")
    return project, config, core, MemoryManagement(core, InstallationMaintenance(ctx))


def _payload(cwd, session, text):
    return dict(
        hook_event_name="UserPromptSubmit",
        session_id=session,
        prompt_id="TEST-prompt",
        turn_id="TEST-turn",
        prompt=text,
        cwd=str(cwd),
    )


def test_hook_recall_links_the_captured_prompt(tmp_path):
    project, config, core, owner = _installation(tmp_path)
    hook = CodexHookHandler(config, core=core)
    try:
        hook.handle_payload(_payload(project, "TEST-hook-session", "TEST telescope compass material"))
        assert hook.core.recall_diagnostics.flush()
        rows = owner.recalls(session="TEST-hook-session")["items"]
        assert len(rows) == 1
        assert rows[0]["capture"]["state"] == "persisted"
        assert rows[0]["query"]["refs"]
    finally:
        hook.close()


def test_unbound_hook_attempt_is_visible_and_private_attempt_is_absent(tmp_path):
    _project, config, core, owner = _installation(tmp_path)
    hook = CodexHookHandler(config, core=core)
    try:
        assert (
            hook.handle_payload(_payload(tmp_path / "TEST-outside", "TEST-unbound", "TEST telescope compass material"))
            == {}
        )
        assert core.recall_diagnostics.flush()
        rows = owner.recalls(session="TEST-unbound")["items"]
        assert len(rows) == 1
        assert "scope_unbound" in rows[0]["reasons"]
        owner.private_on(target="global")
        assert (
            hook.handle_payload(_payload(tmp_path / "TEST-outside", "TEST-private-unbound", "TEST private telescope"))
            == {}
        )
        assert core.recall_diagnostics.flush()
        assert owner.recalls(session="TEST-private-unbound")["items"] == []
    finally:
        hook.close()


@pytest.mark.parametrize(
    ("failure", "stage", "reason"),
    [
        ("prepare_deadline", "prepare", "deadline_exceeded"),
        ("confirmation_busy", "confirmation_write", "storage_busy"),
    ],
)
def test_compiled_hook_refusal_records_its_stage(shared_log_store, tmp_path, monkeypatch, failure, stage, reason):
    """A prepared deadline and a lock during final validation withhold text with distinct receipts."""
    root, _homes, _client, _scope = shared_log_store
    _seed_shared_brief(shared_log_store)
    hook = CodexHookHandler.from_home(str(_codex_client(root, tmp_path)), "codex")
    check = session_injection._release_refusal
    checks = 0

    def fail_prepare(*args, **kwargs):
        raise ContractError("DEADLINE_EXCEEDED")

    def fail_write_check(*args, **kwargs):
        nonlocal checks
        checks += 1
        if checks == 2:
            raise TruthWriterBusyError(role="truth_connection", scope="other_process")
        return check(*args, **kwargs)

    if failure == "prepare_deadline":
        monkeypatch.setattr(hook.core, "prepare_session_injection", fail_prepare)
    else:
        monkeypatch.setattr(session_injection, "_release_refusal", fail_write_check)
    try:
        payload = _payload(tmp_path, "TEST-refusal", "TEST-project 配色是什么？")
        assert hook.handle_payload(payload) == {}
        assert checks == (2 if failure == "confirmation_busy" else 0)
        log = hook.core.recall_diagnostics
        assert log.flush()
        rows = log.store.list(entry_id="codex")
        assert len(rows) == 1
        assert rows[0]["items_delivered"] > 0
        assert rows[0]["delivery_failure"] == {"stage": stage, "reason": reason}
    finally:
        hook.close()


@pytest.mark.parametrize("host", ["codex", "claude-code", "workbuddy", "dsh"])
def test_each_client_hook_uses_the_core_log(shared_log_store, tmp_path, host):
    from scope_recall.adapters.hermes.shared_entries import attach_shared_record, client_entry_record

    from tests.host.codex.test_shared_client import NOW

    root, _homes, _client, scope = shared_log_store
    home = tmp_path / ("TEST-log-" + host)
    entry = "test-log-" + host
    attach_shared_record(
        root,
        client_entry_record(
            host=host,
            home=home,
            entry_id=entry,
            display_name=host,
            attached_at=NOW,
            allowed_scope_ids=[scope],
            writable_scope_ids=[scope],
            capture_scope_id=scope,
        ),
        now=NOW,
    )
    hook = CodexHookHandler.from_home(str(home), host)
    try:
        payload = _payload(tmp_path, "TEST-shared-log", "TEST telescope compass material")
        payload["generation_id"] = "TEST-generation"
        hook.handle_payload(payload)
        core = hook.core
        assert core.recall_diagnostics.flush()
        owner_context = TrustedContext(
            core.storage.binding, "TEST-owner", core.storage.binding.scope_ids, "host_generated"
        )
        rows = MemoryManagement(core, InstallationMaintenance(owner_context)).recalls()["items"]
        assert len(rows) == 1
        assert rows[0]["entry_id"] == entry
        assert rows[0]["query"]["refs"]
    finally:
        hook.close()
