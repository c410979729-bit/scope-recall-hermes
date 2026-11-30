"""A pass that finds the truth writer held is busy, and a busy pass is retried after a pause.

A worker pass that raises TruthWriterBusyError, say while a maintenance command pages the embedding
queue, must not exit as failed: a failed pass stops the supervisor until the next autostart wake five
minutes later, and nothing has failed, since another writer holds the database.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from io import StringIO

import pytest
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.writer_lease import TruthWriterBusyError
from scope_recall.runtime import worker_entry
from scope_recall.runtime.scheduling import BUSY_BACKOFF_SECONDS, SupervisorControl, supervise

from tests.contract.test_finite_supervisor import NOW, fixture, queue
from tests.contract.test_runtime_worker_entry import _binding, _config_payload, _write_config


@pytest.mark.parametrize("error", [TruthWriterBusyError(), sqlite3.OperationalError("database is locked")])
def test_a_pass_that_finds_the_writer_held_is_busy_not_failed(tmp_path, monkeypatch, error):
    binding = _binding(tmp_path / "data")
    MemoryCore(CoreConfig(binding)).initialize()
    config_path = _write_config(tmp_path / "worker.json", _config_payload(binding))

    def held(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(worker_entry, "_drain_once", held)
    output = StringIO()

    assert worker_entry.run_worker(config_path, output=output) == 75
    payload = json.loads(output.getvalue())
    assert payload["status"] == "busy"
    assert payload["capability_gaps"] == ["worker_writer_busy"]


@pytest.mark.parametrize("policy", ["allow", "revoked", "private", "expired", "resumed", "forgotten"])
def test_host_prompt_survives_a_busy_writer_and_a_fresh_worker(tmp_path, policy):
    """The reply may finish before SQLite can take the prompt; another process can still admit it."""
    from dataclasses import replace

    from scope_recall.core import entry_control, private
    from scope_recall.core.capture_inbox import replay_inbox
    from scope_recall.core.deadline import RequestDeadline, using_request_deadline
    from scope_recall.core.events import prepare_capture

    core, cfg, _ = fixture(tmp_path)
    context = replace(cfg.context(), actor_origin="human_direct")
    if policy == "private":
        private.open_interval(core.storage, core.clock, context, target="session", session=context.session_id)
    event = {
        "protocol_version": "1.1",
        "source_event_key": "TEST-busy/prompt",
        "source_revision": 1,
        "role": "user",
        "origin": "human_direct",
        "content": "TEST save the cobalt scanner calibration.",
        "occurred_at": core.clock.utc_now(),
        "recorded_at": core.clock.utc_now(),
        "time_precision": "instant",
        "capture_state": "complete",
        "evidence_refs": [],
    }
    capture = event
    if policy == "resumed":
        capture = replace(prepare_capture(event, context), entry_version=0)
        with core.storage.write(context) as tx:
            for state in ("paused", "normal"):
                entry_control.change(tx, context, "local", state, "TEST owner", core.clock.utc_now())
    scope_id = next(iter(context.allowed_scope_ids))
    original = None
    if policy == "forgotten":
        saved = core.record_event(context, event, scope_id=scope_id)
        ref = saved.event_refs[0].ref
        original = core.source(context, ref, 1)
        assert original is not None
    with sqlite3.connect(core.storage.path, isolation_level=None) as writer:
        writer.execute("BEGIN IMMEDIATE")
        try:
            budget = 0.0 if policy == "expired" else 0.05
            with using_request_deadline(RequestDeadline.from_budget(budget)):
                receipt = core.record_host_event(
                    context, capture, scope_id=scope_id, host_scope=None, remaining_seconds=budget
                )
            assert receipt.durability == ("not_persisted" if policy in {"private", "resumed"} else "queued")
            if policy == "private":
                assert receipt.error_code == "PRIVATE_MODE"
            elif policy == "resumed":
                assert "entry_state:paused" in receipt.gaps
            elif policy != "expired":
                assert "capture_wait:sqlite_writer" in receipt.gaps
            with core.storage.read(context) as reader:
                assert reader._check().execute("SELECT count(*) FROM capture_inbox").fetchone()[0] == 0
        finally:
            writer.execute("ROLLBACK")

    if original is not None:
        from tests.contract.test_full_backup import _forget

        _forget(core, context, original)

    fresh = MemoryCore(CoreConfig(core.config.binding))
    receipts = replay_inbox(
        fresh.storage,
        fresh.clock,
        context,
        authorize=lambda _: frozenset() if policy == "revoked" else context.allowed_scope_ids,
        remaining_seconds=3,
    )
    allowed = policy in {"allow", "expired"}
    assert [item.durability for item in receipts] == (["persisted"] if allowed else [])
    if original is not None:
        assert fresh.source(context, original.ref, original.revision) is None
    else:
        captured = fresh.said_in_session(context, scope_id, [("user", event["content"], event["occurred_at"], None)])
        assert captured == (allowed,)
    assert not tuple((core.config.binding.data_directory / "capture-staging").glob("*.json"))
    assert not replay_inbox(fresh.storage, fresh.clock, context, authorize=lambda _: context.allowed_scope_ids)


def test_a_busy_pass_is_retried_after_a_pause_not_at_once(tmp_path):
    core, cfg, path = fixture(tmp_path)
    queue(core, cfg, ref="TEST-now")
    elapsed = [0.0]
    calls = []

    def drain(_remaining):
        calls.append(elapsed[0])
        if len(calls) == 1:
            return 75, {"status": "busy"}
        with core.storage.write(cfg.context()) as tx:
            done = tx._check(write=True).execute("UPDATE work_items SET state='done' WHERE state='pending'").rowcount
        return 0, {"completed": done}

    assert (
        supervise(
            path,
            drain,
            clock=lambda: elapsed[0],
            sleep=lambda seconds: elapsed.__setitem__(0, elapsed[0] + seconds),
            utc_now=lambda: NOW + timedelta(seconds=elapsed[0]),
        )
        == 0
    )

    # The third drain is the usual follow-up after progress, one worker interval later.
    assert calls == [0.0, BUSY_BACKOFF_SECONDS, BUSY_BACKOFF_SECONDS + cfg.worker_min_interval_seconds]
    assert SupervisorControl(cfg).read()["state"] == "idle"


def test_refresh_briefs_skips_writer_lease_when_all_scope_signatures_match(tmp_path, monkeypatch):
    """Unchanged session_briefs take zero storage.write locks at worker wakeup; only dirty scopes write."""
    from scope_recall.contracts import TrustedContext
    from scope_recall.core.claims import Qualification
    from scope_recall.core.worker import _refresh_briefs

    from tests.contract.test_claims import draft
    from tests.v11_support import source_event

    scopes = frozenset({f"scope:TEST-brief-{idx}" for idx in range(5)})
    binding = _binding(tmp_path / "brief-data")
    binding = type(binding)(**{**binding.__dict__, "scope_ids": scopes})
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = TrustedContext(binding, "TEST-brief-worker", scopes, "human_direct")

    _refresh_briefs(core.storage, core.clock, ctx, core.clock.monotonic(), 10.0)

    write_calls: list[int] = []
    real_write = core.storage.write

    def counted_write(*args, **kwargs):
        write_calls.append(1)
        return real_write(*args, **kwargs)

    monkeypatch.setattr(core.storage, "write", counted_write)
    _refresh_briefs(core.storage, core.clock, ctx, core.clock.monotonic(), 10.0)
    assert write_calls == [], "clean scopes must not acquire storage.write during _refresh_briefs"

    dirty_scope = "scope:TEST-brief-2"
    one_ctx = TrustedContext(binding, "TEST-brief-writer", frozenset({dirty_scope}), "human_direct")
    receipt = core.record_event(
        one_ctx,
        source_event(content="TEST-project 部署端口统一使用 9410。", source_event_key="TEST-brief/1"),
        scope_id=dirty_scope,
        remaining_seconds=10,
    )
    src = core.source(one_ctx, receipt.event_refs[0].ref, 1)
    proposal = {
        **draft(src, "9410", subject="TEST-project", predicate="部署端口"),
        "kind": "decision",
        "valid_from": core.clock.utc_now(),
        "importance": 4,
    }
    with real_write(ctx) as tx:
        tx.claims.append(
            dirty_scope,
            proposal,
            Qualification("active", "direct_report", "TEST_active"),
            recorded_at=core.clock.utc_now(),
        )
    write_calls.clear()
    _refresh_briefs(core.storage, core.clock, ctx, core.clock.monotonic(), 10.0)
    assert len(write_calls) == 1
    write_calls.clear()
    _refresh_briefs(core.storage, core.clock, ctx, core.clock.monotonic(), 10.0)
    assert write_calls == []


def test_forget_purges_matching_capture_staging_and_doctor_reports_staged(tmp_path):
    from scope_recall.adapters.clients.config import install_codex_scope_recall
    from scope_recall.contracts import TrustedContext
    from scope_recall.core import capture_staging
    from scope_recall.core.capture_inbox import replay_inbox
    from scope_recall.core.deadline import RequestDeadline, using_request_deadline
    from scope_recall.maintenance.doctor import run_doctor

    from tests.contract.test_full_backup import _forget
    from tests.v11_support import source_event

    project = tmp_path / "project"
    project.mkdir(parents=True, exist_ok=True)
    install_root = tmp_path / "install"
    config, core = install_codex_scope_recall(install_root, project_root=project, agent_id="TEST-agent")
    scope = config.audience_scopes["owner_private"]
    binding = config.to_binding()
    ctx = TrustedContext(binding, "TEST-sess", frozenset({scope}), "human_direct")

    target_ev = source_event(
        source_event_key="TEST-stage-del/1",
        content="TEST forgettable staged calibration value.",
        occurred_at=core.clock.utc_now(),
        recorded_at=core.clock.utc_now(),
    )
    saved = core.record_event(ctx, target_ev, scope_id=scope, remaining_seconds=10)
    src = core.source(ctx, saved.event_refs[0].ref, 1)
    assert src is not None

    copy_ev = dict(target_ev, source_revision=2, content="TEST forgettable staged calibration value.")
    keep_ev = source_event(
        source_event_key="TEST-stage-keep/1",
        content="TEST unrelated surviving spectrometer note.",
        occurred_at=core.clock.utc_now(),
        recorded_at=core.clock.utc_now(),
    )
    with sqlite3.connect(core.storage.path, isolation_level=None) as writer:
        writer.execute("BEGIN IMMEDIATE")
        try:
            for item in (copy_ev, keep_ev):
                with using_request_deadline(RequestDeadline.from_budget(0.05)):
                    receipt = core.record_host_event(ctx, item, scope_id=scope, host_scope=None, remaining_seconds=0.05)
                assert receipt.durability == "queued"
        finally:
            writer.execute("ROLLBACK")

    assert capture_staging.count_pending(binding.data_directory) == 2
    report = run_doctor(host="codex", instance_root=install_root)
    assert any(item["name"] == "capture_staging" and item["result"] == "waiting" for item in report.checks)

    _forget(core, ctx, src)
    assert capture_staging.count_pending(binding.data_directory) == 1

    replayed = replay_inbox(
        core.storage, core.clock, ctx, authorize=lambda _: ctx.allowed_scope_ids, remaining_seconds=5
    )
    assert len(replayed) == 1
    assert capture_staging.count_pending(binding.data_directory) == 0


def test_non_inbox_restore_clears_capture_staging(tmp_path):
    from dataclasses import replace

    from scope_recall.core import capture_staging
    from scope_recall.core.deadline import RequestDeadline, using_request_deadline
    from scope_recall.core.restore import (
        InstallationMaintenance,
        export_deletion_ledger,
        replay_deletion_ledger,
        stage_recovery_ledger,
    )

    from tests.v11_support import source_event

    core, cfg, _ = fixture(tmp_path)
    context = replace(cfg.context(), actor_origin="human_direct")
    scope_id = next(iter(context.allowed_scope_ids))
    with sqlite3.connect(core.storage.path, isolation_level=None) as writer:
        writer.execute("BEGIN IMMEDIATE")
        try:
            with using_request_deadline(RequestDeadline.from_budget(0.05)):
                receipt = core.record_host_event(
                    context,
                    source_event(
                        source_event_key="TEST-restore-clear/1",
                        content="TEST transient pre-restore prompt.",
                        occurred_at=core.clock.utc_now(),
                        recorded_at=core.clock.utc_now(),
                    ),
                    scope_id=scope_id,
                    host_scope=None,
                    remaining_seconds=0.05,
                )
            assert receipt.durability == "queued"
        finally:
            writer.execute("ROLLBACK")

    assert capture_staging.count_pending(core.config.binding.data_directory) == 1
    authority = InstallationMaintenance(replace(context, allowed_scope_ids=core.storage.binding.scope_ids))
    ledger = export_deletion_ledger(core.storage, authority, restoring=True)
    stage_recovery_ledger(core.storage, authority, ledger)
    replay_deletion_ledger(core.storage, authority, ledger, preserve_capture_inbox=False)
    assert capture_staging.count_pending(core.config.binding.data_directory) == 0
