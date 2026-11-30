"""Hermes recall delivery and durable opener capture at the interactive boundary."""

import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from dataclasses import asdict, replace

import pytest
from scope_recall.adapters.clients.hermes_resident import HermesResidentHandler
from scope_recall.core import capture_staging, session_brief, session_injection
from scope_recall.core.deadline import RequestDeadline, using_request_deadline
from scope_recall.core.management import MemoryManagement
from scope_recall.core.restore import InstallationMaintenance

from tests.contract.test_claims import draft
from tests.host.hermes.conftest import adapter, hermes_home, initialize_kwargs, installed_core
from tests.v11_support import recall_request, source_event


def test_long_opener_reaches_local_recall_with_its_tail(adapter, monkeypatch):
    provider, _clock = adapter
    core = provider._require_core()
    queries = []
    recall = core.recall_packet

    def record(context, request, **options):
        queries.append((request["query"], context.recent_messages))
        return recall(context, request, **options)

    monkeypatch.setattr(core, "recall_packet", record)
    question = "Where does the synthetic OrchidVault backup run?"
    prompt = "<pasted_content>\n" + "TEST stack trace\n" * 1200 + "</pasted_content>\n" + question
    provider.on_turn_start(1, prompt, turn_id="TEST-tail")
    provider.prefetch(prompt)
    assert queries == [(question, (question,))]


def test_native_snapshot_reaches_brief_and_question_recall(adapter, hermes_home, monkeypatch):
    provider, _clock = adapter
    core = provider._require_core()
    entries = frozenset({"test native preference", "test native user profile"})
    brief, recall = core.session_brief, core.recall_packet
    seen = {}

    def record_brief(context, **options):
        seen["brief"] = options.get("host_memory_entries")
        return brief(context, **options)

    def record_recall(context, request, **options):
        seen["recall"] = options.get("host_memory_entries")
        return recall(context, request, **options)

    memory = hermes_home / "memories"
    memory.mkdir(exist_ok=True)
    settings = hermes_home / "config.yaml"
    settings.write_text("memory:\n  memory_enabled: true\n  user_profile_enabled: true\n", encoding="utf-8")
    (memory / "MEMORY.md").write_text("- test native preference\n", encoding="utf-8")
    (memory / "USER.md").write_text("- test native user profile\n", encoding="utf-8")
    started = time.time() - 5
    for path in (settings, memory / "MEMORY.md", memory / "USER.md"):
        os.utime(path, (started - 5, started - 5))
    with closing(sqlite3.connect(hermes_home / "state.db")) as db, db:
        db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, started_at REAL NOT NULL)")
        db.execute("INSERT INTO sessions VALUES (?, ?)", (provider._require_identity().session_id, started))
    monkeypatch.setattr(core, "session_brief", record_brief)
    monkeypatch.setattr(core, "recall_packet", record_recall)
    provider.prefetch("Where is the TEST project archive?")
    assert seen == {"brief": entries, "recall": entries}


def test_expired_prefetch_never_prepares_or_commits_delivery(adapter, monkeypatch):
    provider, _clock = adapter
    core = provider._require_core()
    calls = []
    confirm = core.confirm_session_brief

    def record(*args, **kwargs):
        calls.append(True)
        return confirm(*args, **kwargs)

    monkeypatch.setattr(core, "confirm_session_brief", record)
    assert provider.prefetch("", hook_started_at=time.monotonic() - 10) == ""
    assert calls == []


def _seed_brief(core, identity):
    context = identity.trusted_context(mutation=True)
    scope_id = identity.local_scope_id
    today = core.clock.utc_now()
    owner_context = replace(context, allowed_scope_ids=context.binding.scope_ids, actor_origin="host_generated")
    owner = MemoryManagement(core, InstallationMaintenance(owner_context))
    owner.set_review_policy(scope_id, True, expected_version=0)
    saved = core.record_event(
        context,
        source_event(content="TEST preferred observatory palette is amber.", occurred_at=today, recorded_at=today),
        scope_id=scope_id,
    ).event_refs[0]
    claim = draft(
        core.source(context, saved.ref, saved.revision),
        "amber",
        kind="preference",
        predicate="palette",
        statement_kind="assertion",
    )
    accepted = core.records.accept_claim_proposals(
        context,
        {
            "protocol_version": "1.1",
            "source_refs": [f"{saved.ref}@{saved.revision}"],
            "claim_proposals": [claim],
            "resume_proposals": [],
            "reference_proposals": [],
        },
        scope_id=scope_id,
    ).items[0]
    (review,) = owner.reviews(source="fact")["items"]
    owner.review_decide(review["key"], "approve", expected_version=review["version"])
    active = core.current_claim(owner_context, accepted.ref)
    assert active is not None and active.state == "active"
    owner.importance(active.ref, expected_revision=active.revision, importance=4, pinned=True)
    with core.storage.write(context) as tx:
        session_brief.rebuild_scope(tx, scope_id, today)
    assert "amber" in core.session_brief(context)["text"]
    return context


@pytest.mark.parametrize("delay_at", ["prepared", "recorded"])
def test_delivery_expiring_at_boundary_preserves_brief_for_next_turn(adapter, monkeypatch, delay_at):
    provider, _clock = adapter
    core = provider._require_core()
    context = _seed_brief(core, provider._require_identity())
    now = [0.0]
    called = []
    obj, name = (core, "prepare_session_injection") if delay_at == "prepared" else (session_injection, "_record")
    method = getattr(obj, name)

    def expire(*args, **kwargs):
        result = method(*args, **kwargs)
        called.append(True)
        now[0] = 0.49  # Leave just 10 ms before the receiving boundary closes.
        return result

    with monkeypatch.context() as patch, using_request_deadline(RequestDeadline.from_budget(0.5, clock=lambda: now[0])):
        patch.setattr(obj, name, expire)
        assert provider.prefetch("") == ""
    assert called == [True]
    with core.storage.read(context) as tx:
        ledger = tx._check().execute("SELECT COUNT(*) FROM session_brief_injections").fetchone()[0]
    assert ledger == 0
    assert "amber" in provider.prefetch("")
    assert provider.prefetch("") == ""


def test_resident_bounds_host_entries_and_preserves_tail(adapter, hermes_home, monkeypatch):
    provider, _clock = adapter
    identity = provider._require_identity()
    handler = HermesResidentHandler.from_home(hermes_home)
    question = "Where does the synthetic OrchidVault backup run?"
    prompt = "<pasted_content>\n" + "TEST stack trace\n" * 1200 + "</pasted_content>\n" + question
    scope = asdict(identity.scope)
    payload = dict(
        scope=scope,
        session_id=identity.session_id,
        request=recall_request(query=prompt, mode="auto"),
        recent_messages=[prompt],
        host_memory_entries=["test native preference", "x" * 5000] + [f"test entry {i}" for i in range(256)],
        prepare_render=True,
    )
    seen = []
    run = handler._execute

    def record(context, request, options, *args):
        seen.append((context.recent_messages, request["query"], options["host_memory_entries"]))
        return run(context, request, options, *args)

    monkeypatch.setattr(handler, "_execute", record)
    try:
        assert "packet" in handler.resident_recall_for(payload, (), (), 2)
        ((recent, query, entries),) = seen
        assert recent == (question,) and query == question
        assert len(entries) == 255 and "test native preference" in entries
        assert all(len(entry) <= 256 for entry in entries)
    finally:
        handler.close()


def test_interactive_opener_stages_and_replays_without_another_turn(adapter, tmp_path, monkeypatch):

    provider, _clock = adapter
    core = provider._require_core()
    identity = provider._require_identity()
    observed = []
    capture = core.record_host_event

    def record(*args, **kwargs):
        receipt = capture(*args, **kwargs)
        observed.append((kwargs["remaining_seconds"], receipt.durability))
        return receipt

    monkeypatch.setattr(core, "record_host_event", record)
    ready = tmp_path / "writer-ready"
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from scope_recall.core.writer_lease import holding_truth_writer_lease\n"
        'with holding_truth_writer_lease(Path(sys.argv[1]), role="worker"):\n'
        "    Path(sys.argv[2]).touch()\n"
        "    sys.stdin.read()\n"
    )
    # The lease is reentrant inside a process. A separate synthetic worker exercises the OS lock.
    with subprocess.Popen(
        [sys.executable, "-B", "-c", script, str(identity.binding.data_directory), str(ready)], stdin=subprocess.PIPE
    ) as worker:
        try:
            deadline = time.monotonic() + 5
            while not ready.exists() and worker.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.exists() and worker.poll() is None
            provider.observe_pre_llm(turn_id="TEST-staged", user_message="TEST durable synthetic opener")
            assert len(observed) == 1
            assert observed[0][0] <= 0.201 and observed[0][1] == "queued"
            assert capture_staging.count_pending(identity.binding.data_directory) == 1
        finally:
            assert worker.stdin is not None
            worker.stdin.close()
            worker.wait(timeout=5)

    context = identity.trusted_context()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if core.status(context).sources == 1:
            break
        time.sleep(0.03)
    assert core.status(context).sources == 1
    assert capture_staging.count_pending(identity.binding.data_directory) == 0
