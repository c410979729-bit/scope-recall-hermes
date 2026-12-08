"""In-process regression coverage for storage, vector, privacy, reranker and maintenance fixes."""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import stat
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from scope_recall.adapters.clients import remote_client, remote_policy, resident_transport
from scope_recall.contracts import ContractError, InstanceBinding, TrustedContext
from scope_recall.core import CoreConfig, MemoryCore, private, secret_patterns
from scope_recall.core.candidate_lifecycle import filter_trigger_terms
from scope_recall.core.evidence_quote import QuoteAnchors
from scope_recall.core.management import MemoryManagement
from scope_recall.core.recall_gatekeeper import GatekeeperCandidate, GatekeeperRequest
from scope_recall.core.reflection_storage import decode_observations
from scope_recall.core.restore import InstallationMaintenance
from scope_recall.core.retained_artifacts import is_link_reparse
from scope_recall.core.schema import PERFORMANCE_INDEXES_1137, SCHEMA_VERSION
from scope_recall.core.storage import SQLiteStorage
from scope_recall.maintenance import (
    autostart,
    cli,
    doctor_recall,
    install_antigravity,
    install_codex,
    install_workbuddy,
    package_health,
    setup_packages,
    ui_api,
)
from scope_recall.maintenance.doctor_report import DoctorReport
from scope_recall.runtime import _http_worker, backup_bundle, local_reranker, rerank_models, scheduling
from scope_recall.runtime.instance_config import RuntimeInstanceConfig
from scope_recall.runtime.remote_clock import private_metadata
from scope_recall.vector.sqlite_store import SQLiteVectorStore

from tests.v11_support import downgrade_store


def _binding(root: Path) -> InstanceBinding:
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    return InstanceBinding(
        agent_id="TEST-agent",
        installation_id="TEST-install",
        data_directory=data,
        scope_ids=frozenset({"TEST-scope"}),
        test_mode=True,
    )


def test_vector_purge_clears_mapped_cache_and_enables_secure_delete(tmp_path: Path) -> None:
    vec_dir = tmp_path / "vec"
    store = SQLiteVectorStore(vec_dir / "vectors.sqlite3", table_name="vectors", dimensions=4, metric="cosine")
    store.open()
    try:
        assert store._conn is not None
        assert store._conn.execute("PRAGMA secure_delete").fetchone()[0] == 1

        def _target(vid: str, ref: str) -> str:
            return json.dumps(
                {
                    "vector_id": vid,
                    "agent_id": "a1",
                    "installation_id": "i1",
                    "logical_scope_id": "s1",
                    "embedding_space": "sp1",
                    "object_kind": "claim",
                    "object_ref": ref,
                    "object_revision": 1,
                    "project_id": None,
                    "branch_id": None,
                }
            )

        store.upsert_records(
            [
                {
                    "id": "v1",
                    "vector": [1.0, 0.0, 0.0, 0.0],
                    "scope_id": "s1",
                    "source": "claim-1",
                    "target": _target("v1", "claim-1"),
                },
                {
                    "id": "v2",
                    "vector": [0.0, 1.0, 0.0, 0.0],
                    "scope_id": "s1",
                    "source": "claim-2",
                    "target": _target("v2", "claim-2"),
                },
            ]
        )
        store.maintain_index()
        hits = store.search([1.0, 0.0, 0.0, 0.0], scope_id="s1", limit=4)
        assert hits and hits[0]["id"] == "v1"
        cache_dir = store._mapped.root
        before_raw = list(cache_dir.glob("*.raw.f32"))
        assert before_raw and before_raw[0].stat().st_size == 2 * 4 * 4

        assert store.purge_governed_members(
            members=[{"kind": "claim", "ref": "claim-1"}],
            agent_id="a1",
            installation_id="i1",
            partitions=[{"scope_id": "s1", "embedding_space": "sp1", "physical_scope_id": "s1"}],
            project_id=None,
            branch_id=None,
            remaining_seconds=5.0,
        )
        assert not before_raw[0].exists(), "purged cache generation file must be physically removed"
        store.maintain_index()
        remaining_hits = store.search([1.0, 0.0, 0.0, 0.0], scope_id="s1", limit=4)
        assert [h["id"] for h in remaining_hits] == ["v2"]
        raw_files = list(cache_dir.glob("*.raw.f32"))
        assert len(raw_files) == 1
        assert raw_files[0].stat().st_size == 4 * 4
    finally:
        store.close()


def test_trigger_terms_drop_stopwords_and_schema_1137_rebuilds_and_indexes(tmp_path: Path) -> None:
    terms = filter_trigger_terms(["the", "a", "is", "你", "自己", "任何", "PostgreSQL", "vLLM", "代理"])
    assert "the" not in terms and "你" not in terms and "自己" not in terms and "任何" not in terms
    assert "PostgreSQL" in terms and "vLLM" in terms

    binding = _binding(tmp_path)
    storage = SQLiteStorage(binding)
    storage.initialize()
    core = MemoryCore(CoreConfig(binding), storage=storage)
    ctx = TrustedContext(binding, "sess-1", binding.scope_ids, "human_direct")
    ev = core.record_event(
        ctx,
        {
            "protocol_version": "1.1",
            "source_event_key": "k-1",
            "source_revision": 1,
            "origin": "human_direct",
            "role": "user",
            "content": "Postgres uses WAL mode.",
            "occurred_at": None,
            "recorded_at": "2026-12-01T00:00:00Z",
            "time_precision": "unknown",
            "capture_state": "complete",
            "evidence_refs": [],
        },
        scope_id="TEST-scope",
    ).event_refs[0]
    claim_ref = (
        core.records.accept_claim_proposals(
            ctx,
            {
                "protocol_version": "1.1",
                "source_refs": [f"{ev.ref}@1"],
                "claim_proposals": [
                    {
                        "kind": "fact",
                        "subject": "Postgres",
                        "predicate": "uses",
                        "value_text": "WAL mode",
                        "conditions": [],
                        "statement_kind": "assertion",
                        "valid_from": None,
                        "valid_to": None,
                        "evidence_spans": [
                            {"source_ref": ev.ref, "source_revision": 1, "quote": "Postgres uses WAL mode."}
                        ],
                    }
                ],
                "resume_proposals": [],
                "reference_proposals": [],
            },
            scope_id="TEST-scope",
        )
        .items[0]
        .ref
    )

    downgrade_store(storage.path, 1136)
    with sqlite3.connect(storage.path) as conn:
        for stmt in PERFORMANCE_INDEXES_1137:
            name = stmt.split("EXISTS ", 1)[1].split(" ON ", 1)[0]
            conn.execute(f"DROP INDEX IF EXISTS {name}")
        conn.execute(
            "INSERT OR REPLACE INTO candidate_lifecycle("
            "candidate_ref,candidate_revision,scope_id,processing_state,reason,rule_version,"
            "evidence_fingerprint,created_at,updated_at) "
            "VALUES(?,1,'TEST-scope','archived','dormant_no_evidence','v1','fp',"
            "'2026-12-01T00:00:00Z','2026-12-01T00:00:00Z')",
            (claim_ref,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO candidate_trigger_terms(candidate_ref,candidate_revision,term) VALUES(?,1,'the')",
            (claim_ref,),
        )
        conn.execute(
            "INSERT OR IGNORE INTO candidate_trigger_terms(candidate_ref,candidate_revision,term) VALUES(?,1,'你')",
            (claim_ref,),
        )

    status = storage.initialize()
    assert status.schema_version == SCHEMA_VERSION
    with sqlite3.connect(storage.path) as conn:
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert {
            "work_subject_state",
            "summary_group_subject",
            "source_scope_role_partition",
            "source_deferred_admission",
            "claim_aliases",
        } <= indexes
        rebuilt = {
            row[0]
            for row in conn.execute(
                "SELECT term FROM candidate_trigger_terms WHERE candidate_ref=?",
                (claim_ref,),
            )
        }
        assert "the" not in rebuilt and "你" not in rebuilt
        assert "postgres" in rebuilt


def test_private_mode_blocks_rebuild_projection_for_full_interval(tmp_path: Path) -> None:
    binding = _binding(tmp_path)
    SQLiteStorage(binding).initialize()
    core = MemoryCore(CoreConfig(binding))
    ctx = TrustedContext(binding, "sess-1", binding.scope_ids, "human_direct")
    ev = core.record_event(
        ctx,
        {
            "protocol_version": "1.1",
            "source_event_key": "priv-1",
            "source_revision": 1,
            "origin": "human_direct",
            "role": "user",
            "content": "Private session message.",
            "occurred_at": None,
            "recorded_at": core.clock.utc_now(),
            "time_precision": "unknown",
            "capture_state": "complete",
            "evidence_refs": [],
        },
        scope_id="TEST-scope",
    ).event_refs[0]
    owner = MemoryManagement(core, InstallationMaintenance(ctx))
    owner.private_on(target="session", session="sess-1", mode="full")
    with core.storage.write(ctx) as tx:
        conn = tx._check()
        manifest = json.dumps([{"ref": ev.ref, "revision": 1}])
        conn.execute(
            "INSERT INTO summary_groups("
            "group_key,kind,subject_ref,scope_id,entry_id,last_activity,state,manifest_json) "
            "VALUES('sg-1','session','sess-1','TEST-scope','local','2026-12-06T00:00:00Z','queued',?)",
            (manifest,),
        )
        conn.execute(
            "INSERT INTO summary_parts("
            "group_key,generation,ordinal,claim_ref,claim_revision,coverage_json,dependencies_json) "
            "VALUES('sg-1',0,0,'claim-sum-1',1,'[]','[]')"
        )
    item = SimpleNamespace(
        work_type="rebuild_projection",
        scope_id="TEST-scope",
        subject_ref="claim-sum-1",
        subject_revision=1,
        project_id=None,
        branch_id=None,
    )
    assert private.work_blocked(core.storage, core.clock, ctx, item) is True


def test_spool_survives_transient_private_check_failure_and_historical_flush(tmp_path: Path, monkeypatch) -> None:
    config = {"host": "codex", "state_dir": tmp_path / "state", "url": "http://127.0.0.1:1"}
    spooled = tmp_path / "kept.json"
    spooled.write_text('{"payload":{"hook_event_name":"Stop"}}', encoding="utf-8")
    monkeypatch.setattr(remote_client, "_private_check", lambda *_a, **_k: None)
    checked, notice = remote_client._checked_hook_body(
        config,
        {"payload": {"hook_event_name": "Stop", "session_id": "s1"}, "observed_at": "2026-12-06T00:00:00Z"},
        "Stop",
        deadline=time.monotonic() + 5.0,
        spooled=spooled,
    )
    assert checked is None and notice is None
    assert spooled.is_file(), "transient private-check failure must preserve spooled hook"

    historical_body = {
        "payload": {"hook_event_name": "Stop", "session_id": "s1"},
        "observed_at": "2026-12-06T00:00:00Z",
    }
    state = {
        "mode": "full",
        "capture_blocked": True,
        "recall_blocked": True,
        "event_decisions": {"2026-12-06T00:00:00Z": False},
        "full_event_decisions": {"2026-12-06T00:00:00Z": False},
    }
    _filtered, live_state = remote_policy.eligible_body(historical_body, state, "codex", historical=False)
    _filtered_hist, hist_state = remote_policy.eligible_body(historical_body, state, "codex", historical=True)
    assert live_state["capture_blocked"] is True
    assert live_state["recall_blocked"] is True
    assert hist_state["capture_blocked"] is False
    assert hist_state["recall_blocked"] is False

    # Pre-private spooled hook must NOT be unlinked while live full mode is active; it stays queued.
    spooled_full = tmp_path / "kept_full.json"
    spooled_full.write_text(json.dumps(historical_body), encoding="utf-8")
    monkeypatch.setattr(remote_client, "_private_check", lambda *_a, **_k: dict(state))
    checked_full, notice_full = remote_client._checked_hook_body(
        config,
        historical_body,
        "Stop",
        deadline=time.monotonic() + 5.0,
        spooled=spooled_full,
    )
    assert checked_full is None and notice_full is None
    assert spooled_full.is_file(), "pre-private spooled hook must be retained while full mode is active"

    # Fresh minimax-code record lines keep calibrated clocks after _stamp_record_clocks for later spool replay.
    now_iso = "2026-12-06T12:00:00Z"
    clock = {"client_at": now_iso, "server_at": now_iso, "received_at": "2026-12-06T12:00:00.050000Z"}
    mm_body = {
        "payload": {"hook_event_name": "Stop", "session_id": "s1"},
        "observed_at": now_iso,
        "clock": clock,
        "fresh_observation": True,
        "record": {"lines": [[10, {"role": "user", "text": "hi", "occurred_at": "2026-12-06T11:59:55Z"}]]},
    }
    remote_client._stamp_record_clocks(mm_body)
    assert mm_body["record"]["lines"][0][1]["clock"] == clock
    replayed = {k: v for k, v in mm_body.items() if k != "fresh_observation"}
    meta = private_metadata(replayed, host="minimax-code")
    assert dict(zip(meta["times"], meta["clocks"], strict=True))["2026-12-06T11:59:55Z"] == clock


def test_fresh_live_events_inherit_clock_while_historical_stays_uncalibrated() -> None:
    now = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)
    clock = {
        "client_at": now.isoformat().replace("+00:00", "Z"),
        "server_at": now.isoformat().replace("+00:00", "Z"),
        "received_at": (now + timedelta(milliseconds=50)).isoformat().replace("+00:00", "Z"),
    }
    fresh_prompt_at = (now - timedelta(seconds=2)).isoformat().replace("+00:00", "Z")
    stale_prompt_at = (now - timedelta(hours=2)).isoformat().replace("+00:00", "Z")

    fresh_meta = private_metadata(
        {
            "observed_at": clock["client_at"],
            "clock": clock,
            "fresh_observation": True,
            "payload": {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s1",
                "prompt": "hello",
                "occurred_at": fresh_prompt_at,
            },
        },
        host="antigravity",
    )
    assert dict(zip(fresh_meta["times"], fresh_meta["clocks"], strict=True))[fresh_prompt_at] == clock

    stale_meta = private_metadata(
        {
            "observed_at": clock["client_at"],
            "clock": clock,
            "fresh_observation": True,
            "payload": {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s1",
                "prompt": "hello",
                "occurred_at": stale_prompt_at,
            },
        },
        host="antigravity",
    )
    assert dict(zip(stale_meta["times"], stale_meta["clocks"], strict=True))[stale_prompt_at] is None


def test_next_wake_schedules_schema_upgrade_on_upgrade_pending(tmp_path: Path, monkeypatch) -> None:
    binding = _binding(tmp_path)
    config = RuntimeInstanceConfig(binding=binding, session_id="worker:test", allowed_scope_ids=binding.scope_ids)

    class _PendingStorage:
        def __init__(self, _binding):
            pass

        def read(self, _ctx, *, remaining_seconds=None):
            raise ContractError("SCHEMA_UNSUPPORTED", "upgrade_pending")

    monkeypatch.setattr(scheduling, "SQLiteStorage", _PendingStorage)
    now = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)
    plan = scheduling.next_wake(config, now=now)
    assert plan.reason == "schema_upgrade"
    assert plan.pending == 1
    assert plan.due_at == "2026-12-06T12:00:00Z"


def test_upgrade_store_cli_accepts_all_entry_hosts() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    cli._add_upgrade_store_arguments(parser)
    parsed = parser.parse_args(["--host", "antigravity", "--instance-root", "/tmp/ag"])
    assert parsed.host == "antigravity"


def test_windows_autostart_domain_user_cleanup_and_missing_task_removal(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(autostart, "_windows", lambda: True)
    monkeypatch.setenv("USERNAME", "alice")
    monkeypatch.setenv("USERDOMAIN", "CORP")
    monkeypatch.setenv("COMPUTERNAME", "LAPTOP01")
    assert autostart._current_user() == r"CORP\alice"
    monkeypatch.setenv("USERDOMAIN", "LAPTOP01")
    assert autostart._current_user() == "alice"

    binding = _binding(tmp_path)
    SQLiteStorage(binding).initialize()
    cfg_path = binding.data_directory / "runtime-config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "binding": {
                    "agent_id": binding.agent_id,
                    "installation_id": binding.installation_id,
                    "data_directory": str(binding.data_directory),
                    "scope_ids": sorted(binding.scope_ids),
                    "test_mode": True,
                },
                "session_id": "worker:test",
                "allowed_scope_ids": sorted(binding.scope_ids),
            }
        ),
        encoding="utf-8",
    )
    from scope_recall.core.installation_copy import copy_task_name, installation_copy_id

    copy_id = installation_copy_id(binding.data_directory, binding.installation_id)
    prepared = {
        "installation_id": binding.installation_id,
        "copy_id": copy_id,
        "enabled": True,
        "task_name": copy_task_name(copy_id),
        "config_path": str(cfg_path),
        "python_executable": sys.executable,
        "env_file": None,
        "xml": "<Task/>",
    }

    def fail_create(cmd, **_kwargs):
        if "/Query" in cmd:
            return subprocess.CompletedProcess(cmd, 1, b"", b"not found")
        return subprocess.CompletedProcess(cmd, 1, b"", b"access denied")

    monkeypatch.setattr(autostart.subprocess, "run", fail_create)
    with pytest.raises(ValueError, match="autostart_registration_failed"):
        autostart.apply(prepared)
    assert not (binding.data_directory / "runtime-autostart.json").exists()

    (binding.data_directory / "runtime-autostart.json").write_text(
        json.dumps({k: v for k, v in prepared.items() if k != "xml"}), encoding="utf-8"
    )
    monkeypatch.setattr(
        autostart.subprocess,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 1, b"", b"cannot find task"),
    )
    removed = autostart.disable(cfg_path, remove=True)
    assert removed["status"] == "removed"


def test_windows_cmd_command_quotes_spaces_and_preserves_plain_paths(tmp_path: Path) -> None:
    plain = tmp_path / "plain" / "scope-recall-hook.cmd"
    spaced = tmp_path / "John Doe" / "scope-recall-hook.cmd"
    assert install_codex._windows_cmd_command(plain) == str(plain.resolve())
    assert install_codex._windows_cmd_command(spaced) == f'"{spaced.resolve()}"'


def test_standalone_endpoints_dir_aligns_with_resident_transport(tmp_path: Path) -> None:
    codex_home = tmp_path / "codex-home"
    (codex_home / "data").mkdir(parents=True)
    (codex_home / "codex-installation.json").write_text("{}", encoding="utf-8")
    assert local_reranker.library_endpoints_dir(codex_home / "data") == resident_transport.endpoints(codex_home)

    hermes_home = tmp_path / "hermes-home"
    (hermes_home / "scope-recall").mkdir(parents=True)
    (hermes_home / "scope-recall" / "installation.json").write_text(
        json.dumps({"schema_version": "scope-recall.hermes-installation.v3", "installation_kind": "local"}),
        encoding="utf-8",
    )
    assert local_reranker.library_endpoints_dir(hermes_home / "scope-recall") == resident_transport.endpoints(
        hermes_home
    )

    # A large (>16 KiB) shared store whose directory is named "scope-recall" must still hash itself, not its parent.
    shared_root = tmp_path / "container" / "scope-recall"
    shared_root.mkdir(parents=True)
    (shared_root / "installation.json").write_text(
        json.dumps({"installation_kind": "shared", "pad": "x" * 24000}), encoding="utf-8"
    )
    assert local_reranker.library_endpoints_dir(shared_root) == resident_transport.endpoints(shared_root)


def test_score_joins_batches_shared_conditional_queries() -> None:
    calls: list[tuple[str, list[str]]] = []

    def fake_scorer(query: str, documents, _remaining: float) -> list[float]:
        calls.append((query, list(documents)))
        if query.startswith("Context:"):
            return [0.001, 0.5]
        if len(documents) == 3:
            return [0.95, 0.001, 0.001]
        return [0.95, 0.95]

    gate = rerank_models.CompositeGatekeeper(mode="reranker", local_scorer=fake_scorer, local_min_score=0.5)
    cands = (
        GatekeeperCandidate(0, ("claim", "a", 1), "claim", "human_direct", "current", "", "seed hop", True),
        GatekeeperCandidate(1, ("claim", "b", 1), "claim", "human_direct", "current", "", "noise tail", True),
        GatekeeperCandidate(2, ("claim", "c", 1), "claim", "human_direct", "current", "", "answer tail", True),
    )
    req = GatekeeperRequest("question", (), cands, joined_evidence=((0, 1), (0, 2)))
    verdict = gate.evaluate(req, remaining_seconds=5.0)
    cond_calls = [docs for query, docs in calls if query.startswith("Context:")]
    assert cond_calls == [["noise tail", "answer tail"]]
    assert verdict.approved_joins == ((("claim", "a", 1), ("claim", "c", 1)),)


def test_secret_patterns_safe_prefix_cut_and_benign_metrics() -> None:
    text = ("a" * 498) + " [REDACTED_SECRET] trailing"
    clipped = secret_patterns.safe_prefix_cut(text, 505)
    assert not secret_patterns.contains_secret_like_text(clipped)
    assert not secret_patterns.contains_secret_like_text("max_token=4096 input_token=128 output_token=64")
    assert not secret_patterns.contains_secret_like_text("credential_file: config/env.json")
    assert not secret_patterns.contains_secret_like_text("classifier=sk-learn-random-forest")
    assert not secret_patterns.contains_secret_like_text("api_key: stored_in_env_file")
    assert secret_patterns.contains_secret_like_text("password: stored_in_MyRealSecretPass2026!")
    assert secret_patterns.contains_secret_like_text("api_key: stored_via_prod_AbCdEf1234567890")
    assert secret_patterns.contains_secret_like_text("sk-learn-foo-sk-1234567890abcdef1234567890abcdef")


def test_evidence_quote_handles_markdown_and_windows_paths_uniquely() -> None:
    anchors = QuoteAnchors(r"Deploy **ScopeRecall** under `F:\ScopeRecall\shared\memory.sqlite3` now.")
    span_md = anchors.locate("Deploy ScopeRecall under F:\\ScopeRecall\\shared\\memory.sqlite3")
    assert span_md is not None
    # Windows paths containing \t/\n/\r/\b/\f must survive Markdown stripping without JSON-escape corruption.
    anchors_tn = QuoteAnchors(r"目录在 **C:\temp\new** 这里")
    assert anchors_tn.locate(r"目录在 C:\temp\new 这里") is not None
    anchors_rbf = QuoteAnchors(r"路径是 `C:\repo\backup\files` 结束")
    assert anchors_rbf.locate(r"路径是 C:\repo\backup\files 结束") is not None
    parsed = decode_observations('```json\n{"observations": []}\n```', [], [])
    assert parsed == []


@pytest.mark.skipif(os.name != "nt", reason="Windows NTFS reparse tags are Windows-only")
def test_onedrive_cloud_reparse_allowed_while_mount_point_rejected() -> None:
    cloud_info = SimpleNamespace(st_mode=stat.S_IFREG, st_file_attributes=0x400, st_reparse_tag=0x9000001A)
    mount_tag = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
    mount_info = SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=0x400, st_reparse_tag=mount_tag)
    assert is_link_reparse(cloud_info) is False  # type: ignore[arg-type]
    assert is_link_reparse(mount_info) is True  # type: ignore[arg-type]


def test_backup_bundle_falls_back_when_hard_link_unsupported(tmp_path: Path, monkeypatch) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    sample = stage / "hello.txt"
    sample.write_text("payload", encoding="utf-8")
    out = tmp_path / "bundle.zip"
    manifest = {"files": [{"path": "hello.txt", "size_bytes": sample.stat().st_size}]}

    def fail_link(*_args, **_kwargs):
        raise OSError(errno.EXDEV, "hard links unsupported on exFAT")

    monkeypatch.setattr(backup_bundle.os, "link", fail_link)
    backup_bundle._write_archive(stage, out, manifest)
    assert out.is_file() and out.stat().st_size > 0
    with pytest.raises(backup_bundle.BackupBundleError, match="refusing to overwrite"):
        backup_bundle._write_archive(stage, out, manifest)


def test_http_worker_supports_https_proxy_tunnel(monkeypatch) -> None:
    monkeypatch.setattr(_http_worker.urllib.request, "proxy_bypass", lambda _h: False)
    monkeypatch.setattr(
        _http_worker.urllib.request,
        "getproxies",
        lambda: {"https": "https://proxy-user:pass@proxy.corp:8443"},
    )
    conn = _http_worker._open_https_connection("api.example.com", 443, deadline=time.monotonic() + 5.0)
    assert isinstance(conn, _http_worker._HTTPSProxyConnection)
    assert conn.host == "proxy.corp" and conn.port == 8443


def test_doctor_recall_is_read_only(tmp_path: Path, monkeypatch) -> None:
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    called: list[str] = []

    def fail_write(*_args, **_kwargs):
        called.append("write")
        raise AssertionError("doctor_recall must not mutate recall.sqlite3")

    monkeypatch.setattr(core.recall_diagnostics, "expire", fail_write)
    monkeypatch.setattr(core.recall_diagnostics, "flush", fail_write)
    monkeypatch.setattr(doctor_recall, "MemoryCore", lambda *_a, **_k: core)
    report = DoctorReport(host="hermes", status="ok")
    doctor_recall.check_recall_log(report, binding)
    assert called == []


def test_ui_confirm_retains_preview_on_transient_error(tmp_path: Path, monkeypatch) -> None:
    binding = _binding(tmp_path)
    SQLiteStorage(binding).initialize()
    core = MemoryCore(CoreConfig(binding))
    ctx = TrustedContext(binding, "sess-1", binding.scope_ids, "human_direct")
    api = ui_api.UIApi(MemoryManagement(core, InstallationMaintenance(ctx)))
    preview = api.preview({"action": "private-on", "target": "global", "mode": "full"})
    original_apply = api._apply
    attempts = {"n": 0}

    def flaky_apply(plan):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ContractError("STORAGE_UNAVAILABLE", "busy")
        return original_apply(plan)

    monkeypatch.setattr(api, "_apply", flaky_apply)
    with pytest.raises(ContractError, match="STORAGE_UNAVAILABLE"):
        api.confirm({"id": preview["id"], "confirmed": True})
    assert preview["id"] in api.previews
    receipt = api.confirm({"id": preview["id"], "confirmed": True})
    assert receipt["action"] == "private-on"
    assert preview["id"] not in api.previews


def test_installer_env_var_alignment_package_health_and_pip_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("WORKBUDDY_CONFIG_DIR", raising=False)
    monkeypatch.setenv("CODEBUDDY_CONFIG_DIR", str(tmp_path / "wb"))
    assert install_workbuddy.default_home() == tmp_path / "wb"
    monkeypatch.setenv("SCOPE_RECALL_ANTIGRAVITY_HOME", str(tmp_path / "ag"))
    assert install_antigravity.default_home() == tmp_path / "ag"

    health = package_health.dependency_health(
        ["onnxruntime>=1.19,<2; extra == 'rerank-onnx'"],
        version_lookup=lambda _name: "1.20.0",
    )
    assert health["status"] == "ok"
    assert health["requirements"][0]["extra"] == "rerank-onnx"

    venv = tmp_path / "venv"
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    scripts.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    py = scripts / ("python.exe" if os.name == "nt" else "python")
    py.write_text("", encoding="utf-8")
    (scripts / ("pip.exe" if os.name == "nt" else "pip")).write_text("", encoding="utf-8")
    monkeypatch.setattr(setup_packages, "probe_python_package", lambda _p: {})
    monkeypatch.setattr(setup_packages.shutil, "which", lambda _n: None)
    chosen, cmd, err = setup_packages.choose_python("hermes", py, explicit=True)
    assert chosen == py and err is None and cmd[:3] == [str(py), "-m", "pip"]


def test_purge_rotates_uncompacted_prior_delete_and_releases_shared_ro_handle(tmp_path: Path) -> None:
    from scope_recall.vector.sqlite_store import SharedReadonlySQLiteVectorStore

    vec_dir = tmp_path / "vec_stale"
    db_path = vec_dir / "vectors.sqlite3"
    store = SQLiteVectorStore(db_path, table_name="vectors", dimensions=4, metric="cosine")
    ro = SharedReadonlySQLiteVectorStore(db_path, table_name="vectors", dimensions=4, metric="cosine")
    store.open()
    try:
        rows = [
            {
                "id": f"v{i}",
                "vector": [1.0, 0.0, 0.0, 0.0],
                "scope_id": "s1",
                "source": f"claim-{i}",
                "target": json.dumps(
                    {
                        "vector_id": f"v{i}",
                        "agent_id": "a1",
                        "installation_id": "i1",
                        "logical_scope_id": "s1",
                        "embedding_space": "sp1",
                        "object_kind": "claim",
                        "object_ref": f"claim-{i}",
                        "object_revision": 1,
                        "project_id": None,
                        "branch_id": None,
                    }
                ),
            }
            for i in range(10)
        ]
        store.upsert_records(rows)
        store.maintain_index()
        ro.open_existing()
        assert ro.search([1.0, 0.0, 0.0, 0.0], scope_id="s1", limit=2)
        old_raw = list(store._mapped.root.glob("*.raw.f32"))
        assert old_raw
        # Delete 1 of 10 rows (10% < 20% compaction threshold), leaving raw float32 bytes inside old .raw.f32.
        store.delete_by_ids(["v0"])
        store.maintain_index()
        assert old_raw[0].exists()
        # Subsequent physical purge for claim-0 finds ids == [] in vector_records yet MUST rotate & unlink old cache.
        assert store.purge_governed_members(
            members=[{"kind": "claim", "ref": "claim-0"}],
            agent_id="a1",
            installation_id="i1",
            partitions=[{"scope_id": "s1", "embedding_space": "sp1", "physical_scope_id": "s1"}],
            project_id=None,
            branch_id=None,
            remaining_seconds=5.0,
        )
        assert not old_raw[0].exists(), "uncompacted prior delete must be purged from disk even with live RO handle"
    finally:
        ro.close()
        store.close()


def test_windows_autostart_cleans_control_file_on_schtasks_timeout(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(autostart, "_windows", lambda: True)
    binding = _binding(tmp_path)
    SQLiteStorage(binding).initialize()
    cfg_path = binding.data_directory / "runtime-config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "binding": {
                    "agent_id": binding.agent_id,
                    "installation_id": binding.installation_id,
                    "data_directory": str(binding.data_directory),
                    "scope_ids": sorted(binding.scope_ids),
                    "test_mode": True,
                },
                "session_id": "worker:test",
                "allowed_scope_ids": sorted(binding.scope_ids),
            }
        ),
        encoding="utf-8",
    )
    from scope_recall.core.installation_copy import copy_task_name, installation_copy_id

    copy_id = installation_copy_id(binding.data_directory, binding.installation_id)
    prepared = {
        "installation_id": binding.installation_id,
        "copy_id": copy_id,
        "enabled": True,
        "task_name": copy_task_name(copy_id),
        "config_path": str(cfg_path),
        "python_executable": sys.executable,
        "env_file": None,
        "xml": "<Task/>",
    }

    def timeout_create(cmd, **_kwargs):
        if "/Query" in cmd:
            return subprocess.CompletedProcess(cmd, 1, b"", b"not found")
        raise subprocess.TimeoutExpired(cmd, 15)

    monkeypatch.setattr(autostart.subprocess, "run", timeout_create)
    with pytest.raises(ValueError, match="autostart_registration_failed"):
        autostart.apply(prepared)
    assert not (binding.data_directory / "runtime-autostart.json").exists()
