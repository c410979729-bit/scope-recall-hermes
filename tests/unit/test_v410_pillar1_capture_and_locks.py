"""Capture and delivery guarantees over isolated SQLite stores."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest
from scope_recall.adapters.clients.handler import CodexHookHandler
from scope_recall.contracts import ContractError
from scope_recall.core import CoreConfig, MemoryCore, capture_inbox, capture_staging
from scope_recall.core.claims import Qualification

from tests.host.codex.conftest import install_codex_scope_recall
from tests.v11_support import context, source_event


@pytest.fixture
def store(tmp_path):
    ctx = replace(context(tmp_path / "truth"), project_id="TEST-project")
    core = MemoryCore(CoreConfig(ctx.binding))
    core.initialize()
    return core, ctx


def _rows(core, sql):
    with closing(sqlite3.connect(core.storage.path)) as conn:
        return conn.execute(sql).fetchall()


@pytest.mark.parametrize("staged", [False, True])
def test_terminal_inbox_rows_leave_other_partitions_room(store, staged):
    core, ctx = store
    errors = ("VERSION_CONFLICT:rekeyed", "GAVE_UP|old|12|rekey|ValueError")
    with core.storage.write(ctx) as tx:
        tx._check(write=True).executemany(
            "INSERT INTO capture_inbox(token,scope_id,project_id,created_at,payload_json,last_error_code) "
            "VALUES(?,'TEST-scope','TEST-other',?,?,?)",
            [
                (f"terminal-{n:03}", f"2026-01-{n // 24 + 1:02}T{n % 24:02}:00:00Z", "{}", errors[n % 2])
                for n in range(257)
            ],
        )
    event = source_event(source_event_key="TEST-inbox", content="TEST capture survives a full dead-letter history.")
    if staged:
        prepared = capture_inbox._prepared_ingress(event, ctx)
        token, body = capture_inbox._envelope(core.storage, ctx, prepared, "TEST-scope", None)
        body["entry_state_version"] = 0
        assert capture_staging.keep(ctx.binding.data_directory, core.storage.path, "TEST-scope", token, body)
    else:
        token, _ = capture_inbox.enqueue(core.storage, core.clock, ctx, event, scope_id="TEST-scope", host_scope=None)
        assert token
    receipts = capture_inbox.replay_inbox(
        core.storage, core.clock, ctx, authorize=lambda _: ctx.allowed_scope_ids, remaining_seconds=5
    )
    assert [receipt.durability for receipt in receipts] == ["persisted"]
    assert _rows(core, "SELECT count(*),min(token) FROM capture_inbox") == [(256, "terminal-001")]
    assert capture_staging.count_pending(ctx.binding.data_directory) == 0


def test_terminal_byte_cap_preserves_newest_rows_and_live_rekeys(store, monkeypatch):
    core, ctx = store
    monkeypatch.setattr(capture_inbox, "MAX_INBOX_ITEMS", 3)
    monkeypatch.setattr(capture_inbox, "MAX_TERMINAL_BYTES", 5)
    codes = (
        "VERSION_CONFLICT:rekeyed",
        "GAVE_UP|old|12|rekey|ValueError",
        "VERSION_CONFLICT",
        "DEFERRED|old|2099-01-01T00:00:00Z|1|rekey|ValueError",
    )
    with core.storage.write(ctx) as tx:
        tx._check(write=True).executemany(
            "INSERT INTO capture_inbox(token,scope_id,project_id,created_at,payload_json,last_error_code) "
            "VALUES(?,'TEST-scope','TEST-other',?,'{}',?)",
            [(f"row-{index}", f"2026-01-01T00:0{index}:00Z", code) for index, code in enumerate(codes)],
        )
        # Each payload occupies four UTF-8 bytes, even though it has three characters.
        tx._check(write=True).execute(
            "UPDATE capture_inbox SET payload_json=? WHERE token IN ('row-0','row-1')", ('"ü"',)
        )
    event = source_event(source_event_key="TEST-inbox-bytes", content="TEST bounded terminal history.")
    token, _ = capture_inbox.enqueue(core.storage, core.clock, ctx, event, scope_id="TEST-scope", host_scope=None)
    assert _rows(core, "SELECT token FROM capture_inbox ORDER BY token") == sorted(
        [(token,), ("row-1",), ("row-2",), ("row-3",)]
    )
    with pytest.raises(ContractError) as error:
        capture_inbox.enqueue(
            core.storage,
            core.clock,
            ctx,
            dict(event, source_event_key="TEST-full-active"),
            scope_id="TEST-scope",
            host_scope=None,
        )
    assert (error.value.code, error.value.field) == ("STORAGE_UNAVAILABLE", "ingress_capacity")


@pytest.fixture
def prompt_hook(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    config, core = install_codex_scope_recall(tmp_path / "install", project_root=project)
    clock = SimpleNamespace(mono=100.0, utc_now=core.clock.utc_now)
    clock.monotonic = lambda: clock.mono
    hook = CodexHookHandler(config, core=core, clock=clock)
    hook._prompt_budget = 6.0
    payload = dict(hook_event_name="UserPromptSubmit", session_id="TEST-hook", cwd=str(project))
    yield hook, clock, payload
    hook.close()


def test_background_capture_wakes_worker_for_durable_receipt(prompt_hook, monkeypatch):
    hook, _clock, payload = prompt_hook
    hook.background_prompt_capture = True
    launched = []
    unblock = Event()
    commit = capture_inbox._commit

    def wait_to_commit(*args, **kwargs):
        assert unblock.wait(5)
        return commit(*args, **kwargs)

    monkeypatch.setattr(capture_inbox, "_commit", wait_to_commit)
    monkeypatch.setattr(hook, "ensure_runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(hook, "launch_worker", lambda session, _aud, **kwargs: launched.append((session, kwargs)))
    try:
        hook.handle_payload(dict(payload, turn_id="turn-1", prompt="TEST durable capture before worker wake."))
        assert _rows(hook.core, "SELECT count(*) FROM capture_inbox") == [(1,)]
        assert len(launched) == 1
        assert launched[0][0] == payload["session_id"]
        assert launched[0][1]["require_persisted"] is False
    finally:
        unblock.set()
        if hook.pending_capture is not None:
            assert hook.pending_capture.done.wait(5)


def test_local_resident_capture_leaves_time_for_recall(prompt_hook, monkeypatch):
    hook, _clock, payload = prompt_hook
    hook.resident_recall = lambda *args, **kwargs: None
    record = hook.core.record_host_event
    waits = []

    def observed(*args, remaining_seconds, **kwargs):
        waits.append(remaining_seconds)
        return record(*args, remaining_seconds=remaining_seconds, **kwargs)

    monkeypatch.setattr(hook.core, "record_host_event", observed)
    with closing(sqlite3.connect(hook.core.storage.path, isolation_level=None)) as competing_writer:
        competing_writer.execute("BEGIN IMMEDIATE")
        hook.handle_payload(dict(payload, turn_id="turn-1", prompt="TEST captures with a resident."))
    assert waits == [0.6]
    assert hook.call.queued
    assert capture_staging.count_pending(hook.core.storage.binding.data_directory) == 1


def _queue_candidate(core, ctx):
    raw = "TEST-instrument accepts sapphire as its finish."
    event = source_event(source_event_key="TEST-candidate", content=raw)
    receipt = core.record_event(ctx, event, scope_id="TEST-scope")
    ref = receipt.event_refs[0]
    proposal = dict(
        kind="decision",
        subject="TEST-instrument",
        predicate="finish",
        value_text="sapphire",
        conditions=[],
        statement_kind="decision",
        valid_from=event["occurred_at"],
        valid_to=None,
        evidence_spans=[dict(source_ref=ref.ref, source_revision=ref.revision, quote=raw)],
    )
    with core.storage.write(ctx) as tx:
        claim = tx.claims.append(
            "TEST-scope",
            proposal,
            Qualification("proposed", "inferred_suggestion", "TEST_candidate"),
            recorded_at=core.clock.utc_now(),
        )
        tx.candidates.register(claim.ref, claim.revision, observed_at=core.clock.utc_now())
        tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE work_type IN ('consolidate','embed')")


@pytest.mark.parametrize("lease_seconds", [60.0, 1.0])
def test_candidate_model_budget_fits_lease_and_short_lease_refunds_attempt(store, lease_seconds):
    core, ctx = store
    _queue_candidate(core, ctx)
    budgets = []

    def evaluate(_candidate, sources, *, remaining_seconds):
        budgets.append(remaining_seconds)
        return json.dumps(
            dict(
                protocol_version="1.1",
                source_refs=[f"{source.ref}@{source.revision}" for source in sources],
                claim_proposals=[],
                resume_proposals=[],
                reference_proposals=[],
            )
        )

    core.drain_worker(
        ctx,
        max_items=1,
        lease_seconds=lease_seconds,
        remaining_seconds=115,
        consolidation=SimpleNamespace(evaluate_candidate=evaluate),
    )
    if lease_seconds == 60:
        assert len(budgets) == 1 and 0 < budgets[0] <= 58
    else:
        assert budgets == []
        assert _rows(core, "SELECT state,attempt FROM work_items WHERE work_type='evaluate_candidate'") == [
            ("pending", 0)
        ]
        assert _rows(core, "SELECT model_attempted_at FROM candidate_evaluations") == [(None,)]


@pytest.mark.parametrize("expires_after_confirmation", [False, True])
def test_late_output_leaves_only_historical_delivery(prompt_hook, monkeypatch, expires_after_confirmation):
    hook, clock, payload = prompt_hook
    audience = hook.audience_of(payload)
    ctx = hook.context(audience, "TEST-seed", "human_direct")
    for topic, value in (("Polaris", "9443"), ("Vega", "8118")):
        hook.core.record_event(
            ctx,
            source_event(source_event_key=f"TEST-{topic}", content=f"TEST {topic} deployment port is {value}."),
            scope_id=hook.config.audience_scopes["project"],
        )
    first = hook.handle_payload(dict(payload, turn_id="first", prompt="Polaris deployment port"))
    assert "9443" in first["hookSpecificOutput"]["additionalContext"]
    deliveries = "SELECT * FROM session_brief_injections ORDER BY object_ref"
    usage = "SELECT brief_tokens,recall_tokens FROM session_brief_sessions"
    prior = _rows(hook.core, deliveries), _rows(hook.core, usage)
    assert prior[0] and prior[1][0][1] > 0
    prepare = hook.core.prepare_session_injection
    confirm = hook.core.confirm_session_brief
    confirmed = []

    def near_deadline(*args, **kwargs):
        prepared = prepare(*args, **kwargs)
        if not expires_after_confirmation:
            clock.mono += 5.99
        return prepared

    def confirm_and_maybe_expire(*args, **kwargs):
        reason = confirm(*args, **kwargs)
        confirmed.append(reason)
        if expires_after_confirmation:
            clock.mono += 6.1
        return reason

    monkeypatch.setattr(hook.core, "prepare_session_injection", near_deadline)
    monkeypatch.setattr(hook.core, "confirm_session_brief", confirm_and_maybe_expire)
    result = hook.handle_payload(dict(payload, turn_id="second", prompt="Vega deployment port"))
    assert result == {}
    assert confirmed == (["brief_delivered"] if expires_after_confirmation else [])
    assert (_rows(hook.core, deliveries), _rows(hook.core, usage)) == prior

    monkeypatch.setattr(hook.core, "prepare_session_injection", prepare)
    monkeypatch.setattr(hook.core, "confirm_session_brief", confirm)
    retry = hook.handle_payload(dict(payload, turn_id="retry", prompt="Vega deployment port"))
    assert "8118" in retry["hookSpecificOutput"]["additionalContext"]
