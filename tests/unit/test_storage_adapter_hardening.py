"""Regression tests for storage, Windows path safety, adapter isolation, and resident resource sharing."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from scope_recall.adapters.clients import antigravity, hermes_resident, remote_client
from scope_recall.adapters.hermes import kept_captures, tool_surface
from scope_recall.adapters.hermes.capture_retry import RetryCapture
from scope_recall.adapters.hermes.installation import build_installation_manifest
from scope_recall.adapters.host_identity import HermesRuntimeScope, _owner_grants
from scope_recall.adapters.shared_entries import (
    attach_shared_entry,
    attach_shared_record,
    client_entry_record,
    may_inspect_entry_home,
    new_shared_payload,
    read_shared_payload,
    write_shared_payload,
)
from scope_recall.contracts import ContractError, InstanceBinding, TrustedContext
from scope_recall.core import CoreConfig, MemoryCore
from scope_recall.core.backup_primitives import atomic_write
from scope_recall.core.capture import record_event
from scope_recall.core.consolidation_summary import grounded_sentences
from scope_recall.core.evidence_quote import QuoteAnchors
from scope_recall.core.retained_artifacts import extended_path
from scope_recall.core.storage import SQLiteStorage
from scope_recall.core.truth_connection import connect_readonly_sqlite
from scope_recall.core.worker_consolidation import _undecorate_claim
from scope_recall.maintenance import doctor, install_antigravity, install_codex
from scope_recall.maintenance.install_common import InstallError
from scope_recall.maintenance.shared import _is_agent_scope_recall_dir
from scope_recall.runtime.instance import RuntimeInstance, default_vector_factory
from scope_recall.runtime.instance_config import RuntimeInstanceConfig, VectorRuntimeConfig
from scope_recall.vector.sqlite_store import (
    _SHARED_RO_POOL,
    SharedReadonlySQLiteVectorStore,
    SQLiteVectorStore,
)

from tests.unit.test_antigravity_record import step as agy_step

NOW = "2026-11-17T08:00:00Z"


def _binding(root: Path, scope: str = "scope:test:owner", *, test_mode: bool = True) -> InstanceBinding:
    return InstanceBinding(
        installation_id="inst-hardening",
        agent_id="TEST-agent",
        data_directory=root,
        scope_ids=frozenset({scope}),
        installation_kind="shared",
        test_mode=test_mode,
    )


def _source_event(key: str, content: str) -> dict[str, object]:
    return {
        "protocol_version": "1.1",
        "source_event_key": key,
        "source_revision": 1,
        "role": "user",
        "content": content,
        "occurred_at": NOW,
        "recorded_at": NOW,
        "time_precision": "instant",
        "capture_state": "complete",
        "evidence_refs": [],
        "origin": "human_direct",
    }


def _runtime_scope(entry_id: str = "entry-a") -> HermesRuntimeScope:
    return HermesRuntimeScope(
        platform="cli",
        user_id="TEST-owner",
        chat_type="dm",
        chat_id="chat-1",
        thread_id="thread-1",
        agent_identity="TEST-agent",
        agent_workspace="TEST-ws",
        agent_context="main",
        entry_id=entry_id,
    )


def test_atomic_write_and_mapped_vector_cache_survive_long_paths(tmp_path: Path):
    deep = tmp_path / ("segment_" + "a" * 50) / ("segment_" + "b" * 50) / ("segment_" + "c" * 50)
    target = deep / "checkpoint.json"
    atomic_write(target, b'{"ok":true}\n')
    assert extended_path(target).read_bytes() == b'{"ok":true}\n'
    assert not list(extended_path(deep).glob(".sr.*.tmp"))

    # Mapped cache paths add ~115 chars (.cache/<32hex>-<64hex>.prefix.f32); ensure long cache files work.
    vec_dir = tmp_path / ("v_" + "a" * 45) / ("v_" + "b" * 45)
    extended_path(vec_dir).mkdir(parents=True, exist_ok=True)
    db_path = vec_dir / "vectors.sqlite3"
    store = SQLiteVectorStore(db_path, table_name="vectors", dimensions=4)
    try:
        store.open()
        store.upsert_records(
            [
                {
                    "id": "v1",
                    "scope_id": "scope:test:owner",
                    "source": "claim",
                    "target": json.dumps(
                        {
                            "object_kind": "claim",
                            "object_ref": "claim:1",
                            "object_revision": 1,
                            "embedding_space": "test-space",
                        }
                    ),
                    "updated_at": NOW,
                    "vector": [1.0, 0.0, 0.0, 0.0],
                }
            ]
        )
        store.maintain_index(max_rows=16)
        hits = store.search_scopes([1.0, 0.0, 0.0, 0.0], scope_ids=("scope:test:owner",), limit=2)
        assert [hit["id"] for hit in hits] == ["v1"]
    finally:
        store.close()


def test_shared_readonly_vector_store_shares_one_backing_store_and_upgrades_safely(tmp_path: Path):
    store_root = tmp_path / "store"
    store_root.mkdir()
    vec_dir = store_root / "vectors"
    vec_dir.mkdir()
    writer = SQLiteVectorStore(vec_dir / "vectors.sqlite3", table_name="vectors", dimensions=4)
    try:
        writer.open()
        writer.upsert_records(
            [
                {
                    "id": "v-shared-1",
                    "scope_id": "scope:test:owner",
                    "source": "claim",
                    "target": "{}",
                    "updated_at": NOW,
                    "vector": [1.0, 0.0, 0.0, 0.0],
                }
            ]
        )
    finally:
        writer.close()

    binding = _binding(store_root)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    vec_cfg = VectorRuntimeConfig(
        backend="sqlite",
        storage_dir=vec_dir,
        table_name="vectors",
        dimensions=4,
        metric="cosine",
        test_injection_override=True,
    )
    cfg = RuntimeInstanceConfig(
        binding=binding,
        session_id="sess-ro",
        allowed_scope_ids=binding.scope_ids,
        vector=vec_cfg,
    )
    aux = SimpleNamespace(query_embedding=lambda _text, remaining_seconds=1.0: [1.0, 0.0, 0.0, 0.0])
    rt1 = RuntimeInstance(cfg, core=core, auxiliary=aux, _vector_factory=default_vector_factory)
    rt2 = RuntimeInstance(cfg, core=core, auxiliary=aux, _vector_factory=default_vector_factory)
    try:
        assert rt1._ensure_vector_port(allow_create=False) is not None
        assert rt2._ensure_vector_port(allow_create=False) is not None
        assert isinstance(rt1._vector_store, SharedReadonlySQLiteVectorStore)
        assert isinstance(rt2._vector_store, SharedReadonlySQLiteVectorStore)
        assert rt1._vector_store._entry is rt2._vector_store._entry
        assert rt1._vector_store._entry is not None
        assert rt1._vector_store._entry.refcount == 2

        # Upgrading rt1 to writable keeps its displaced RO handle alive until rt1.close()
        # so concurrent readers finish safely, and must not mutate rt2's shared read-only store.
        assert rt1._ensure_vector_port(allow_create=True) is not None
        assert not getattr(rt1._vector_store, "_is_shared_readonly", False)
        assert rt2._vector_store._entry is not None
        assert rt2._vector_store._entry.refcount == 2
        assert rt2._vector_store.count_rows() == 1
        rt1.close()
        assert rt2._vector_store._entry.refcount == 1
        assert rt2._vector_store.count_rows() == 1
    finally:
        rt1.close()
        rt2.close()
    assert not any(key[0] == os.path.normcase(str((vec_dir / "vectors.sqlite3").resolve())) for key in _SHARED_RO_POOL)


def test_unknown_host_isolation_and_fail_closed_entry_home_inspection(tmp_path: Path):
    root = tmp_path / "shared"
    write_shared_payload(root, new_shared_payload(root, agent_id="TEST-agent"))
    seed = tmp_path / "seed"
    seed.mkdir()
    attach_shared_entry(
        root,
        build_installation_manifest(seed, agent_id="TEST-agent", user_id="TEST-owner", agent_workspace="TEST-ws"),
        entry_id="seed",
        display_name="TEST seed",
        now=NOW,
    )
    payload = read_shared_payload(root)
    seed_scopes = list(payload["entries"][0]["scope_ids"])
    payload["entries"].append(
        {
            "entry_id": "future-entry",
            "host": "future-unknown-host",
            "home": str(tmp_path / "future"),
            "display_name": "Future Host",
            "attached_at": NOW,
            "scope_ids": seed_scopes,
            "audiences": [],
        }
    )
    write_shared_payload(root, payload)

    binding = InstanceBinding(
        installation_id=payload["installation_id"],
        agent_id=payload["agent_id"],
        data_directory=root,
        scope_ids=frozenset(payload["scope_ids"]),
        installation_kind="shared",
        test_mode=bool(payload.get("test_mode", False)),
    )
    grants = _owner_grants(binding)
    assert "seed" in grants
    assert "future-entry" not in grants
    assert may_inspect_entry_home({"host": "future-unknown-host"}) is False
    assert may_inspect_entry_home({"host": "hermes"}) is True


def test_shared_resident_entries_skips_remote_forwarded_client_entries(tmp_path: Path):
    root = tmp_path / "shared"
    write_shared_payload(root, new_shared_payload(root, agent_id="TEST-agent"))
    seed = tmp_path / "seed"
    seed.mkdir()
    attach_shared_entry(
        root,
        build_installation_manifest(seed, agent_id="TEST-agent", user_id="TEST-owner", agent_workspace="TEST-ws"),
        entry_id="seed",
        display_name="TEST seed",
        now=NOW,
    )
    scope = next(row for row in read_shared_payload(root)["entries"][0]["audiences"] if row["kind"] == "owner_private")
    local_home = tmp_path / "local-codex"
    remote_home = tmp_path / "remote-codex"
    for entry_id, home in (("local-entry", local_home), ("remote-entry", remote_home)):
        attach_shared_record(
            root,
            client_entry_record(
                host="codex",
                home=home,
                entry_id=entry_id,
                display_name=entry_id,
                attached_at=NOW,
                allowed_scope_ids=scope["allowed_scope_ids"],
                writable_scope_ids=scope["writable_scope_ids"],
                capture_scope_id=scope["capture_scope_id"],
            ),
            now=NOW,
        )
    (remote_home / "scope-recall" / "remote-server.json").write_text('{"schema":"scope-recall.remote-server/1"}')

    payload = read_shared_payload(root)
    binding = InstanceBinding(
        installation_id=payload["installation_id"],
        agent_id=payload["agent_id"],
        data_directory=root,
        scope_ids=frozenset(payload["scope_ids"]),
        installation_kind="shared",
        test_mode=bool(payload.get("test_mode", False)),
    )
    yielded = [cfg.entry_id for cfg, _attached in hermes_resident.shared_resident_entries(binding)]
    assert "local-entry" in yielded
    assert "remote-entry" not in yielded


def test_kept_captures_load_isolates_entries_in_shared_store(tmp_path: Path):
    binding = _binding(tmp_path)
    scope = "scope:test:owner"
    for entry_id, key in (("entry-a", "evt-a"), ("entry-b", "evt-b")):
        ctx = TrustedContext(binding, "sess-1", frozenset({scope}), "human_direct", entry_id=entry_id)
        capture = RetryCapture(
            ctx,
            {
                "source_event_key": key,
                "source_revision": 1,
                "role": "user",
                "content": f"hello from {entry_id}",
                "occurred_at": NOW,
                "origin": "human_direct",
            },
            (),
            scope,
            _runtime_scope(entry_id),
            0.0,
        )
        assert kept_captures.keep(binding, (key, 1), capture) is True

    loaded_a, more_a = kept_captures.load(binding, skip=set(), room=10, entry_id="entry-a")
    assert [identity for identity, _cap in loaded_a] == [("evt-a", 1)]
    assert more_a is False
    loaded_b, more_b = kept_captures.load(binding, skip=set(), room=10, entry_id="entry-b")
    assert [identity for identity, _cap in loaded_b] == [("evt-b", 1)]
    assert more_b is False


def test_capture_event_recovers_already_persisted_when_inbox_entry_gone(tmp_path: Path):
    binding = InstanceBinding(
        installation_id="inst-interim",
        agent_id="TEST-agent",
        data_directory=tmp_path,
        scope_ids=frozenset({"scope:test:owner"}),
        installation_kind="local",
        test_mode=True,
    )
    context = TrustedContext(binding, "sess-interim", binding.scope_ids, "human_direct")
    event = _source_event("turn:interim:1", "remember the deployment port is 9443")
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    first = record_event(core.storage, core.clock, context, event, scope_id="scope:test:owner")
    assert first.durability == "persisted", first

    # Replaying identical content with a drained/missing inbox token must settle as duplicate, not ACCESS_DENIED.
    replay = record_event(
        core.storage,
        core.clock,
        context,
        event,
        scope_id="scope:test:owner",
        _inbox_token="already-drained-token",
    )
    assert replay.disposition == "duplicate"
    assert replay.durability == "persisted"

    # Different content with a missing inbox token must still fail closed with cancelled / ACCESS_DENIED.
    tampered = {**event, "content": "different content under same key"}
    refused = record_event(
        core.storage,
        core.clock,
        context,
        tampered,
        scope_id="scope:test:owner",
        _inbox_token="already-drained-token",
    )
    assert refused.disposition == "cancelled"
    assert refused.durability == "not_persisted"
    assert refused.error_code == "ACCESS_DENIED"

    # Same key + same content from a DIFFERENT session must NOT match the stored fingerprint.
    other_session = TrustedContext(binding, "sess-other", binding.scope_ids, "human_direct")
    cross_session = record_event(
        core.storage,
        core.clock,
        other_session,
        event,
        scope_id="scope:test:owner",
        _inbox_token="already-drained-token",
    )
    assert cross_session.disposition == "cancelled"
    assert cross_session.error_code == "ACCESS_DENIED"


def test_antigravity_preinvocation_suppresses_unresolved_and_normalizes_crlf(tmp_path: Path):
    session = str(uuid4())
    path = tmp_path / "antigravity" / "brain" / session / ".system_generated" / "logs" / "transcript_full.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = agy_step(0, content="line one\nline two", created_at=NOW)
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    payload = {
        "conversationId": session,
        "workspacePaths": [str(tmp_path)],
        "transcriptPath": str(path),
        "lastUserInput": "line one\r\nline two",
        "invocationNum": 0,
        "initialNumSteps": 1,
    }
    matched = antigravity.normalize(payload, "PreInvocation")
    assert matched["turn_id"] == "step:0"
    assert matched["prompt"] == "line one\nline two"

    # Missing transcript path or unresolved prompt returns {} instead of an empty UserPromptSubmit.
    assert antigravity.normalize({**payload, "transcriptPath": None}, "PreInvocation") == {}
    assert antigravity.normalize({**payload, "initialNumSteps": 2}, "PreInvocation") == {}


def test_remote_client_recall_only_preserves_workbuddy_routing_fields():
    body = {
        "payload": {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "s1",
            "prompt": "hello",
            "agent_id": "subagent-1",
            "generation_id": "gen-1",
            "extra_secret": "drop-me",
        }
    }
    wb = remote_client._recall_only(body, host="workbuddy")["payload"]
    assert wb["agent_id"] == "subagent-1"
    assert wb["generation_id"] == "gen-1"
    assert "extra_secret" not in wb

    cc = remote_client._recall_only(body, host="claude-code")["payload"]
    assert "agent_id" not in cc
    assert "generation_id" not in cc


def test_tool_surface_detects_vectors_via_runtime_config(tmp_path: Path):
    recaller = SimpleNamespace(outcome="answered")
    answered = (
        {"packet": {"items": []}},
        {"recall_vectors": False, "recall_vector_gap": "vector_unavailable", "last_reason": None},
    )
    adapter_with_vec = SimpleNamespace(
        home=tmp_path,
        _host_runtime=SimpleNamespace(
            configured=True,
            runtime=SimpleNamespace(query_vectors_available=True, config=SimpleNamespace(vector=object())),
        ),
    )
    adapter_without_vec = SimpleNamespace(
        home=tmp_path,
        _host_runtime=SimpleNamespace(
            configured=True,
            runtime=SimpleNamespace(query_vectors_available=False, config=SimpleNamespace(vector=None)),
        ),
    )
    # When local runtime has vectors configured and resident hit a local vector fault, return None to trigger fallback.
    assert tool_surface._interpret_resident_answer(adapter_with_vec, recaller, answered, timeout_sentinel=False) is None
    # When no vectors are configured locally, accept the lexical resident packet.
    assert tool_surface._interpret_resident_answer(adapter_without_vec, recaller, answered, timeout_sentinel=False) == {
        "packet": {"items": []}
    }


def test_windows_install_helpers_and_shared_cache_dir_detection(tmp_path: Path):
    # install_codex escapes '%' and rejects quotes/newlines in Windows .cmd launchers.
    cmd_bytes = install_codex._windows_hook_launcher_bytes(
        Path("C:/Users/100%valid/python.exe"),
        tmp_path / "scope-recall" / "codex-installation.json",
    )
    assert b"100%%valid" in cmd_bytes
    with pytest.raises(InstallError):
        install_codex._windows_hook_launcher_bytes(
            Path('C:/bad"quote/python.exe'),
            tmp_path / "scope-recall" / "codex-installation.json",
        )

    # Cache-only %LOCALAPPDATA%\scope-recall directory is not treated as an agent home.
    cache_only = tmp_path / "scope-recall"
    (cache_only / "models").mkdir(parents=True)
    (cache_only / "hook-endpoints").mkdir(parents=True)
    assert _is_agent_scope_recall_dir(cache_only) is False
    (cache_only / "memory.sqlite3").write_bytes(b"")
    assert _is_agent_scope_recall_dir(cache_only) is True

    # connect_readonly_sqlite handles '#' and '?' in path names safely.
    weird_dir = tmp_path / "dir#1"
    weird_dir.mkdir()
    db_file = weird_dir / "test.sqlite3"
    with closing(sqlite3.connect(db_file)) as conn:
        conn.execute("CREATE TABLE t(x INT)")
        conn.execute("INSERT INTO t VALUES (42)")
        conn.commit()
    with closing(connect_readonly_sqlite(db_file)) as ro:
        assert ro.execute("SELECT x FROM t").fetchone()[0] == 42


def test_consolidation_statement_kind_and_summary_grounding_resilience():
    for raw_kind in ("Preference", " FACT ", "constraint", "assertion"):
        claim = {"statement_kind": raw_kind}
        _undecorate_claim(claim, {}, lenient_batch=True)
        assert claim["statement_kind"] == "assertion"

    text = "The server runs on port 8443. Backup runs every Sunday."
    src = SimpleNamespace(
        ref="src:1",
        revision=1,
        event={"content": text},
        consolidation_window=None,
    )
    sentences, spans = grounded_sentences(
        {
            "sentences": [
                {
                    "text": "The server runs on port 8443.（已截断，全文 500 字符）",
                    "source_ref": "src:1@1",
                    "source_revision": 1,
                },
                {
                    "text": "hallucinated non-existent sentence",
                    "source_ref": "src:1",
                    "source_revision": 1,
                },
            ]
        },
        [src],
    )
    assert len(sentences) == 1 and len(spans) == 1
    assert "8443" in sentences[0]

    anchors = QuoteAnchors("alpha「beta」")
    loc = anchors.locate('alpha"beta"')
    assert loc == (0, len("alpha「beta」"))
    # Ambiguous repeated normalized occurrences remain rejected by contract.
    ambiguous = QuoteAnchors("alpha「beta」 alpha「beta」")
    assert ambiguous.locate('alpha"beta"') is None


def test_doctor_local_account_isolates_malformed_entry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    root = tmp_path / "shared"
    write_shared_payload(root, new_shared_payload(root, agent_id="TEST-agent"))
    seed = tmp_path / "seed"
    seed.mkdir()
    attach_shared_entry(
        root,
        build_installation_manifest(seed, agent_id="TEST-agent", user_id="TEST-owner", agent_workspace="TEST-ws"),
        entry_id="seed",
        display_name="TEST seed",
        now=NOW,
    )
    payload = read_shared_payload(root)
    payload["entries"].append(
        {
            "entry_id": "broken-entry",
            "host": "codex",
            "home": str(tmp_path / "broken"),
            "display_name": "Broken",
            "attached_at": NOW,
            "scope_ids": list(payload["scope_ids"]),
            "local_account_id": "trigger-error",
            "audiences": [],
        }
    )
    write_shared_payload(root, payload)

    real_state = doctor._entry_account_state

    def flaky_state(local_account_id, audiences):
        if local_account_id == "trigger-error":
            raise ValueError("corrupt entry state")
        return real_state(local_account_id, audiences)

    monkeypatch.setattr(doctor, "_entry_account_state", flaky_state)
    report = doctor.DoctorReport(host="hermes", status="ok")
    report.shared_store = {"entry_id": "seed"}
    accounts, _active = doctor._check_local_account(report, seed, _binding(root), root)
    assert "seed" in accounts
    assert "broken-entry" not in accounts


def test_install_antigravity_case_insensitive_systemroot(monkeypatch: pytest.MonkeyPatch):
    if os.name != "nt":
        pytest.skip("Windows PowerShell SystemRoot check")
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    argv = [r"C:\Python\python.exe", "-I", "-B", "-m", "scope_recall.adapters.codex.hook_entry"]
    built = install_antigravity.command(argv)
    # Lowercase only the launcher prefix (before -NoLogo), leaving Base64 payload exact.
    launcher, sep, rest = built.partition(" -NoLogo ")
    assert sep
    lowered = launcher.lower() + sep + rest
    assert install_antigravity._hook_arguments(lowered) == argv


def test_shared_readonly_refuses_all_write_methods_and_survives_concurrent_rw_upgrade(tmp_path: Path):
    store_root = tmp_path / "store"
    store_root.mkdir()
    vec_dir = store_root / "vec"
    vec_dir.mkdir()
    db_path = vec_dir / "vectors.sqlite3"
    seed = SQLiteVectorStore(db_path, table_name="TEST_vec", dimensions=2)
    seed.open()
    seed.upsert_records(
        [
            {
                "id": "v1",
                "scope_id": "scope:test:owner",
                "source": "e1",
                "target": json.dumps({"object_kind": "event", "object_ref": "e1", "object_revision": 1}),
                "updated_at": NOW,
                "vector": [1.0, 0.0],
            }
        ]
    )
    seed.close()

    ro = SharedReadonlySQLiteVectorStore(db_path, table_name="TEST_vec", dimensions=2)
    ro.open_existing()
    try:
        for method_name, call_args in (
            ("open", ()),
            ("upsert_records", ([],)),
            ("delete_by_ids", ([],)),
            ("fenced_upsert_records", ()),
            ("purge_governed_members", ()),
            ("maintain_index", ()),
            ("import_legacy_page", ()),
            ("note_missing_legacy", ()),
            ("allow_requested_reembedding", ()),
        ):
            with pytest.raises(RuntimeError, match="shared read-only vector store"):
                getattr(ro, method_name)(*call_args)
    finally:
        ro.close()

    # Verify concurrent RO -> RW upgrade keeps RO alive until runtime.close() and cleanly releases pool.
    binding = _binding(store_root)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    cfg = RuntimeInstanceConfig(
        binding=binding,
        session_id="sess-rw",
        allowed_scope_ids=binding.scope_ids,
        vector=VectorRuntimeConfig(
            backend="sqlite",
            storage_dir=vec_dir,
            table_name="TEST_vec",
            dimensions=2,
            metric="cosine",
            test_injection_override=True,
        ),
    )
    aux = SimpleNamespace(query_embedding=lambda _text, remaining_seconds=1.0: [1.0, 0.0])
    runtime = RuntimeInstance(cfg, core=core, auxiliary=aux, _vector_factory=default_vector_factory)
    try:
        runtime._ensure_vector_port(allow_create=False)
        old_ro = runtime._vector_store
        assert isinstance(old_ro, SharedReadonlySQLiteVectorStore)
        runtime._ensure_vector_port(allow_create=True)
        assert isinstance(runtime._vector_store, SQLiteVectorStore)
        assert not isinstance(runtime._vector_store, SharedReadonlySQLiteVectorStore)
        # Displaced RO handle stays valid for any concurrent reader until runtime.close().
        assert old_ro.count_rows() == 1
    finally:
        runtime.close()
    assert old_ro._entry is None
    assert not any(key[1] == "TEST_vec" for key in _SHARED_RO_POOL)


def test_capture_retry_start_wakes_sleeping_thread_and_kept_captures_room_ignores_other_entries(tmp_path: Path):
    import threading

    from scope_recall.adapters.hermes.capture_retry import CaptureRetry

    adapter = SimpleNamespace(_lock=threading.RLock(), _initialized=True)
    retry = CaptureRetry(adapter)
    done = threading.Event()
    woke = threading.Event()

    def sleeper():
        if retry.wake.wait(5.0):
            woke.set()
        done.set()

    worker = threading.Thread(target=sleeper, daemon=True)
    worker.start()
    try:
        with adapter._lock:
            retry.thread = worker
            retry.captures[("evt-1", 1)] = SimpleNamespace()
            retry.start()
        assert woke.wait(2.0), "start() must wake a thread sleeping on disk_retry_at when new captures arrive"
    finally:
        retry.wake.set()
        done.wait(2.0)

    binding = _binding(tmp_path)
    ctx_a = TrustedContext(binding, "sess-a", binding.scope_ids, "human_direct", entry_id="entry-a")
    ctx_b = TrustedContext(binding, "sess-b", binding.scope_ids, "human_direct", entry_id="entry-b")
    scope = HermesRuntimeScope("cli", "owner", "private", "chat", "t1", "TEST-agent", "ws", "primary")
    kept_captures.keep(
        binding, ("evt-a", 1), RetryCapture(ctx_a, _source_event("evt-a", "a"), (), "scope:test:owner", scope, 1.0)
    )
    kept_captures.keep(
        binding, ("evt-b", 1), RetryCapture(ctx_b, _source_event("evt-b", "b"), (), "scope:test:owner", scope, 1.0)
    )
    loaded, more = kept_captures.load(binding, skip=set(), room=1, entry_id="entry-a")
    assert [ident for ident, _ in loaded] == [("evt-a", 1)]
    assert more is False


def test_tool_surface_shared_entries_and_mcp_ownership():
    from scope_recall.adapters.hermes.tool_surface import _interpret_resident_answer

    # Tool surface must NOT override query_vectors_available=False when config.vector is set.
    adapter_false = SimpleNamespace(
        _host_runtime=SimpleNamespace(
            configured=True,
            runtime=SimpleNamespace(query_vectors_available=False, config=SimpleNamespace(vector=object())),
        )
    )
    recaller = SimpleNamespace(outcome="answered")
    answered = (
        {"packet": {"items": []}},
        {"last_reason": "ok", "recall_vectors": False, "recall_vector_gap": "vector_unavailable"},
    )
    assert _interpret_resident_answer(adapter_false, recaller, answered, timeout_sentinel=False) == answered[0]

    # Account-pinned Hermes entries respect local_account_matches and fail closed on malformed pins.
    assert may_inspect_entry_home({"host": "hermes"}) is True
    assert may_inspect_entry_home({"host": "hermes", "local_account_id": None}) is True
    assert may_inspect_entry_home({"host": "hermes", "local_account_id": "invalid-other-account"}) is False
    other_pin = "sid:S-1-5-21-999999-999999-999999-1001" if os.name == "nt" else "uid:4294967294"
    assert may_inspect_entry_home({"host": "hermes", "local_account_id": other_pin}) is False

    # CodexMCPServer.close() never closes externally injected core.recall_diagnostics.
    from scope_recall.adapters.clients.mcp_server import CodexMCPServer

    closed: list[object] = []
    srv = object.__new__(CodexMCPServer)
    srv._host_runtime = None
    srv._owns_host_runtime = False
    srv._owns_core = False
    srv.core = SimpleNamespace(recall_diagnostics=SimpleNamespace(close=lambda timeout=1.0: closed.append(timeout)))
    srv.close()
    assert closed == []


def test_hook_endpoint_stop_token_gate_and_resident_isolation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import hashlib
    import threading
    import weakref

    from scope_recall.adapters.clients import hermes_resident
    from scope_recall.adapters.clients.local_endpoint import HookEndpoint
    from scope_recall.adapters.clients.remote_server import _TokenGate

    def _run_sync(coro) -> None:
        try:
            coro.send(None)
        except StopIteration:
            return
        finally:
            coro.close()

    closed: list[str] = []
    ep = object.__new__(HookEndpoint)
    ep._stopped = threading.Event()
    ep._route_lock = threading.Lock()
    ep._server = None
    ep.path = tmp_path / "ep.json"
    ep.kept = SimpleNamespace(close=lambda: None)
    ep.routes = {("k", "codex"): SimpleNamespace(close=lambda: closed.append("route"))}
    ep.stop()
    assert ep.routes == {}
    assert closed == ["route"]
    with pytest.raises(RuntimeError, match="hook_endpoint_stopped"):
        ep._route(SimpleNamespace(home=tmp_path, host="codex", runtime_config_path=tmp_path / "r.json"))

    refreshed: list[int] = []
    shutdown_closed: list[int] = []
    token = "secret-test-token"

    async def dummy_app(scope, receive, send):
        return None

    gate = _TokenGate(
        dummy_app,
        hashlib.sha256(token.encode("utf-8")).hexdigest(),
        env_reloader=SimpleNamespace(refresh=lambda: refreshed.append(1)),
    )
    sentinel = SimpleNamespace(close=lambda: shutdown_closed.append(1))
    gate._finalizers = (weakref.finalize(gate, sentinel.close),)
    _run_sync(
        gate(
            {
                "type": "http",
                "method": "POST",
                "path": "/mcp",
                "headers": [(b"authorization", f"Bearer {token}".encode())],
            },
            None,
            None,
        )
    )
    assert refreshed == [1]
    _run_sync(gate({"type": "lifespan"}, None, None))
    assert shutdown_closed == [1]
    gate.close()
    assert shutdown_closed == [1]

    good_cfg = SimpleNamespace(home=tmp_path / "good", host="codex")
    bad_cfg = SimpleNamespace(home=tmp_path / "bad", host="codex")
    monkeypatch.setattr(hermes_resident, "shared_clients", lambda _b: [(bad_cfg, NOW), (good_cfg, NOW)])
    monkeypatch.setattr(hermes_resident, "read_shared_payload", lambda _d: {"entries": []})

    def flaky_stat(path: Path):
        if "bad" in str(path):
            raise PermissionError("symlink denied")
        return None

    monkeypatch.setattr(hermes_resident, "local_attachment_stat", flaky_stat)
    got = list(hermes_resident.shared_resident_entries(_binding(tmp_path)))
    assert got == [(good_cfg, NOW)]


def test_shared_readonly_close_race_and_failed_drain_upgrade_stay_safe(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    store_root = tmp_path / "store"
    store_root.mkdir()
    vec_dir = store_root / "vec"
    vec_dir.mkdir()
    db_path = vec_dir / "vectors.sqlite3"
    seed = SQLiteVectorStore(db_path, table_name="TEST_race", dimensions=2)
    seed.open()
    seed.upsert_records(
        [
            {
                "id": "v1",
                "scope_id": "scope:test:owner",
                "source": "e1",
                "target": json.dumps({"object_kind": "event", "object_ref": "e1", "object_revision": 1}),
                "updated_at": NOW,
                "vector": [1.0, 0.0],
            }
        ]
    )
    seed.close()

    # Closing h1 mid-open must NOT close the shared backing store while h2 still holds a reference.
    h2 = SharedReadonlySQLiteVectorStore(db_path, table_name="TEST_race", dimensions=2)
    h1 = SharedReadonlySQLiteVectorStore(db_path, table_name="TEST_race", dimensions=2)
    h2.open_existing()
    try:
        assert h2._entry is not None
        shared_store = h2._entry.store
        orig_lock = shared_store._store_locked

        def close_h1_before_postcheck():
            ctx = orig_lock()

            class _Wrapper:
                def __enter__(self):
                    res = ctx.__enter__()
                    h1.close()
                    return res

                def __exit__(self, *args):
                    return ctx.__exit__(*args)

            return _Wrapper()

        monkeypatch.setattr(shared_store, "_store_locked", close_h1_before_postcheck)
        with pytest.raises(RuntimeError, match="not open"):
            h1.open_existing()
        monkeypatch.setattr(shared_store, "_store_locked", orig_lock)
        assert h2._entry is not None and not h2._entry.closed
        assert h2.count_rows() == 1
    finally:
        h1.close()
        h2.close()

    # RO store binds no write ports; failed RW upgrade during drain() degrades to vector_unavailable without crashing.
    binding = _binding(store_root)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    cfg = RuntimeInstanceConfig(
        binding=binding,
        session_id="sess-drain",
        allowed_scope_ids=binding.scope_ids,
        vector=VectorRuntimeConfig(
            backend="sqlite",
            storage_dir=vec_dir,
            table_name="TEST_race",
            dimensions=2,
            metric="cosine",
            test_injection_override=True,
        ),
    )
    aux = SimpleNamespace(
        query_embedding=lambda _text, remaining_seconds=1.0: [1.0, 0.0],
        source_embedding=lambda _text, remaining_seconds=1.0: [1.0, 0.0],
    )
    rt = RuntimeInstance(cfg, core=core, auxiliary=aux, _vector_factory=default_vector_factory)
    try:
        assert rt._ensure_vector_port(allow_create=False) is not None
        assert isinstance(rt._vector_store, SharedReadonlySQLiteVectorStore)
        assert rt._default_embed is None
        assert rt._default_purge is None

        def failing_factory(_vec_cfg):
            raise OSError("readonly disk during drain")

        rt._vector_factory = failing_factory
        summary = rt.drain(remaining_seconds=2.0)
        assert summary is not None
        assert any(gap.startswith("vector_unavailable:") for gap in rt.background_gaps)
        assert rt.vector_retention is None
    finally:
        rt.close()


def test_sqlite_open_existing_cleans_conn_on_pragma_error_and_paused_capture_protects_foreign_inbox(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import shutil

    from scope_recall.core.entry_control import change
    from scope_recall.core.retained_artifacts import extended_path

    # Failure during PRAGMA query_only=ON on a real >=240-char path closes _conn so requires_reopen stays True.
    long_root = tmp_path / ("a" * 50)
    deep = long_root / ("b" * 50) / ("c" * 50) / ("d" * 50)
    db_path = deep / "v.sqlite3"
    assert len(os.path.abspath(os.fspath(db_path))) >= 240
    try:
        seed = SQLiteVectorStore(db_path, table_name="TEST_err", dimensions=2)
        seed.open()
        seed.close()

        broken = SQLiteVectorStore(db_path, table_name="TEST_err", dimensions=2)
        orig_exec = broken._execute

        def boom(sql: str, params=()):
            if "query_only" in sql:
                raise sqlite3.OperationalError("simulated pragma failure")
            return orig_exec(sql, params)

        monkeypatch.setattr(broken, "_execute", boom)
        if os.name == "nt":
            with pytest.raises(sqlite3.OperationalError, match="simulated pragma failure"):
                broken.open_existing()
            assert broken._conn is None
            assert broken.requires_reopen is True
        else:
            broken.open_existing()
            broken.close()
        monkeypatch.undo()
    finally:
        shutil.rmtree(extended_path(long_root) if os.name == "nt" else long_root, ignore_errors=True)

    # Paused entry refuses a foreign scope's _inbox_token instead of deleting it.
    binding = InstanceBinding(
        installation_id="inst-pause",
        agent_id="TEST-agent",
        data_directory=tmp_path / "pause-store",
        scope_ids=frozenset({"scope:test:owner", "scope:test:other"}),
        installation_kind="local",
        test_mode=True,
    )
    binding.data_directory.mkdir()
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx_owner = TrustedContext(binding, "sess-p", frozenset({"scope:test:owner"}), "human_direct")
    ctx_all = TrustedContext(binding, "sess-p", binding.scope_ids, "human_direct")
    with core.storage.write(ctx_all) as tx:
        change(tx, ctx_all, "local", "paused", "owner", NOW)
        tx._check(write=True).execute(
            "INSERT INTO capture_inbox(token,scope_id,project_id,branch_id,created_at,payload_json) "
            "VALUES (?,?,?,?,?,?)",
            ("foreign-tok", "scope:test:other", None, None, NOW, "{}"),
        )
    with pytest.raises(ContractError) as exc_info:
        record_event(
            core.storage,
            core.clock,
            ctx_owner,
            _source_event("turn:p:1", "hello while paused"),
            scope_id="scope:test:owner",
            _inbox_token="foreign-tok",
        )
    assert exc_info.value.code == "ACCESS_DENIED"
    with core.storage.read(ctx_all) as tx:
        still = tx._check().execute("SELECT 1 FROM capture_inbox WHERE token='foreign-tok'").fetchone()
        assert still is not None


def test_consolidation_cleans_blank_conditions_and_isolates_unversioned_artifact_refs():
    from scope_recall.core.source_records import StoredSource
    from scope_recall.core.worker_consolidation import decode_consolidation_result

    src = StoredSource(
        ref="event-1",
        revision=1,
        scope_id="scope:test:owner",
        session_id="sess-1",
        project_id=None,
        branch_id=None,
        content_sha256="0" * 64,
        suppressed=False,
        event={
            "origin": "human_direct",
            "role": "user",
            "content": "请帮我把生产环境的服务端口设为 8443。",
            "occurred_at": NOW,
            "capture_state": "complete",
        },
        capture_gaps=(),
    )
    payload = {
        "claim_proposals": [
            {
                "kind": "fact",
                "subject": "服务",
                "predicate": "端口",
                "value_text": "8443",
                "conditions": ["", "   ", None, "生产环境"],
                "entity_names": ["", "服务", "服务", None],
                "statement_kind": "assertion",
                "valid_from": None,
                "valid_to": None,
                "evidence_spans": [
                    {"source_ref": "event-1", "source_revision": 1, "quote": "生产环境的服务端口设为 8443"}
                ],
            },
            {
                "kind": "fact",
                "subject": "服务",
                "predicate": "坏类型",
                "value_text": "8443",
                "conditions": [123],
                "statement_kind": "assertion",
                "valid_from": None,
                "valid_to": None,
                "evidence_spans": [
                    {"source_ref": "event-1", "source_revision": 1, "quote": "生产环境的服务端口设为 8443"}
                ],
            },
        ],
        "resume_proposals": [
            {
                "goal": {"text": "请帮我把生产环境的服务端口设为 8443", "evidence_refs": ["event-1@1"]},
                "decisions": [],
                "verified_progress": [],
                "open_items": [],
                "blockers": [],
                "next_step": None,
                "next_step_basis": "unknown",
                "artifact_refs": ["unversioned-artifact-id"],
            }
        ],
        "reference_proposals": [
            {
                "mention": "8443",
                "candidate_refs": ["unversioned-artifact-id"],
                "resolved_ref": None,
                "resolution": "unresolved",
                "evidence_refs": ["event-1@1"],
            }
        ],
    }
    rejected = []
    decoded = decode_consolidation_result(json.dumps(payload, ensure_ascii=False), (src,), rejected_items=rejected)
    assert len(decoded["claim_proposals"]) == 1
    assert decoded["claim_proposals"][0]["conditions"] == ["生产环境"]
    assert decoded["claim_proposals"][0]["entity_names"] == ["服务"]
    assert decoded["resume_proposals"] == []
    assert decoded["reference_proposals"] == []
    assert {(r.stage, r.code, r.field) for r in rejected} == {
        ("claim", "INPUT_INVALID", "claim_proposals[1].conditions[0]"),
        ("summary", "DERIVATION_INVALID", "artifact_version"),
        ("summary", "DERIVATION_INVALID", "reference_artifact_ref"),
    }
