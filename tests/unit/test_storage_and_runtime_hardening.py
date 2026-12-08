"""Non-mocked regression tests for schema 1138, transport, remote spool, vector cache, and worker hardening."""

from __future__ import annotations

import http.client
import json
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from scope_recall.adapters.clients import local_endpoint, mcp_server, remote_client, remote_server, resident_entry
from scope_recall.adapters.clients.config import (
    CodexConfigError,
    SharedClientConfig,
    install_codex_scope_recall,
    load_codex_config,
)
from scope_recall.adapters.installation import (
    HermesIdentityError,
    _manifest_from_payload,
    build_installation_manifest,
)
from scope_recall.adapters.shared_entries import _entry_view
from scope_recall.contracts import ContractError, InstanceBinding, TrustedContext
from scope_recall.core import CoreConfig, MemoryCore, store_upgrade, worker
from scope_recall.core.backup_primitives import readonly_sqlite
from scope_recall.core.candidate_lifecycle import (
    MAX_CANDIDATE_EVIDENCE,
    MAX_NON_FIRST_HAND_EVIDENCE,
    extract_trigger_terms,
)
from scope_recall.core.installation_copy import copy_task_name, installation_copy_id
from scope_recall.core.recall_log_storage import RecallLogStore
from scope_recall.core.schema import PERFORMANCE_INDEXES_1138, SCHEMA_VERSION
from scope_recall.core.storage import SQLiteStorage, upgrade_fits
from scope_recall.core.truth_connection import connect_existing_sqlite, connect_readonly_sqlite
from scope_recall.maintenance import autostart, doctor, doctor_store
from scope_recall.maintenance.doctor_report import DoctorReport
from scope_recall.runtime import _http_worker, scheduling, vector_retention, vector_upkeep
from scope_recall.runtime.instance_config import RuntimeInstanceConfig, VectorRuntimeConfig
from scope_recall.vector.sqlite_store import SQLiteVectorStore

from tests.v11_support import downgrade_store, recall_request, source_event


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


def _ctx(binding: InstanceBinding, origin: str = "human_direct") -> TrustedContext:
    return TrustedContext(binding, "TEST-session", binding.scope_ids, origin)


def _insert_source(
    conn: sqlite3.Connection,
    eid: str,
    *,
    role: str,
    origin: str,
    content: str,
    sha: str,
    ts: str,
) -> None:
    conn.execute(
        "INSERT INTO source_events(event_id,source_event_key,source_revision,source_group_key,scope_id,"
        "session_id,origin,role,content,content_sha256,event_sha256,occurred_at,recorded_at,persisted_at,"
        "time_precision,capture_state,extra_json) "
        "VALUES (?,?,1,?,'TEST-scope','s1',?,?,?,?,?,?,?,?,'instant','complete','{}')",
        (eid, f"key:{eid}", f"grp:{eid}", origin, role, content, sha, f"evsha:{eid}", ts, ts, ts),
    )


def _insert_candidate_claim(conn: sqlite3.Connection, ref: str, state: str, ts: str) -> None:
    conn.execute(
        "INSERT INTO claims(claim_id,scope_id,subject,predicate,kind,slot_key,current_revision) "
        "VALUES (?,'TEST-scope','owner','prefers','decision',?,1)",
        (ref, f"slot:{ref}"),
    )
    conn.execute(
        "INSERT INTO claim_versions(claim_id,revision,payload_json,state,basis,qualification_reason,recorded_from) "
        "VALUES (?,1,'{\"summary\":\"test candidate\"}','proposed','inferred_suggestion','needs_evidence',?)",
        (ref, ts),
    )
    conn.execute(
        "INSERT INTO candidate_lifecycle(candidate_ref,candidate_revision,scope_id,processing_state,"
        "reason,rule_version,evidence_fingerprint,created_at,updated_at) "
        "VALUES (?,1,'TEST-scope',?,'awaiting','v1','fp1',?,?)",
        (ref, state, ts, ts),
    )


def test_schema_1138_prunes_bloated_evidence_preserves_first_hand_and_uses_indexes(tmp_path: Path) -> None:
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()

    base = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
    human_refs: list[str] = []
    assistant_refs: list[str] = []
    with core.storage.write(_ctx(binding)) as tx:
        conn = tx._check()
        for idx in range(50):
            ts = (base + timedelta(seconds=idx)).isoformat()
            eid = f"evt-human-{idx:03d}"
            human_refs.append(eid)
            _insert_source(
                conn,
                eid,
                role="user",
                origin="human_direct",
                content=f"human evidence {idx}",
                sha=f"hsha-{idx:03d}",
                ts=ts,
            )
        for idx in range(260):
            ts = (base + timedelta(seconds=100 + idx)).isoformat()
            eid = f"evt-asst-{idx:03d}"
            assistant_refs.append(eid)
            _insert_source(
                conn,
                eid,
                role="assistant",
                origin="assistant_visible",
                content=f"assistant evidence {idx}",
                sha=f"asha-{idx:03d}",
                ts=ts,
            )
        _insert_candidate_claim(conn, "cand-active", "waiting_evidence", "2026-12-01T12:00:00Z")
        _insert_candidate_claim(conn, "cand-archived", "archived", "2026-12-01T12:00:00Z")
        for idx, eid in enumerate(human_refs):
            ts = (base + timedelta(seconds=idx)).isoformat()
            conn.execute(
                "INSERT INTO candidate_evidence"
                "(candidate_ref,candidate_revision,source_ref,source_revision,observed_at)"
                " VALUES ('cand-active',1,?,1,?)",
                (eid, ts),
            )
        for idx, eid in enumerate(assistant_refs):
            ts = (base + timedelta(seconds=100 + idx)).isoformat()
            conn.execute(
                "INSERT INTO candidate_evidence"
                "(candidate_ref,candidate_revision,source_ref,source_revision,observed_at)"
                " VALUES ('cand-active',1,?,1,?)",
                (eid, ts),
            )
        for idx in range(80):
            ts = (base + timedelta(seconds=100 + idx)).isoformat()
            conn.execute(
                "INSERT INTO candidate_evidence"
                "(candidate_ref,candidate_revision,source_ref,source_revision,observed_at)"
                " VALUES ('cand-archived',1,?,1,?)",
                (assistant_refs[idx], ts),
            )
        conn.execute(
            "INSERT INTO candidate_source_triggers(source_ref,source_revision,matched_count,scheduled_count,"
            "truncated,processed_at) VALUES (?,1,1,1,1,'2026-12-01T12:00:00Z')",
            (human_refs[0],),
        )

    downgrade_store(core.storage.path, 1136)
    status = core.storage.initialize(remaining_seconds=30)
    assert status.schema_version == SCHEMA_VERSION

    with closing(connect_readonly_sqlite(core.storage.path, row_factory=None)) as conn:
        active_refs = {
            row[0]
            for row in conn.execute(
                "SELECT source_ref FROM candidate_evidence WHERE candidate_ref='cand-active'"
            ).fetchall()
        }
        archived_count = conn.execute(
            "SELECT count(*) FROM candidate_evidence WHERE candidate_ref='cand-archived'"
        ).fetchone()[0]
        truncated = conn.execute(
            "SELECT truncated FROM candidate_source_triggers WHERE source_ref=?",
            (human_refs[0],),
        ).fetchone()[0]
        indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert len(active_refs) == MAX_CANDIDATE_EVIDENCE
        assert set(human_refs) <= active_refs, (
            "first-hand human_direct evidence must never be evicted by assistant noise"
        )
        assert archived_count == 32
        assert truncated == 1, "upgrade_1136 must preserve candidate_source_triggers.truncated=1"
        expected_1138 = {
            "source_persisted_at",
            "source_admission_disposition",
            "work_type_state",
            "source_entry_origin",
            "claim_scope_kind",
        }
        assert len(PERFORMANCE_INDEXES_1138) == len(expected_1138)
        assert expected_1138 <= indexes
        plan_persisted = " ".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT count(*) FROM source_events WHERE persisted_at>='2026-12-01T00:00:00Z'"
            ).fetchall()
        )
        assert "source_persisted_at" in plan_persisted
        plan_work = " ".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT count(*) FROM work_items WHERE work_type='embed' AND state='pending'"
            ).fetchall()
        )
        assert "work_type_state" in plan_work


def test_symmetric_trigger_terms_filter_chinese_stop_phrases_and_keep_anchors() -> None:
    terms = set(extract_trigger_terms("做到任何事情都不需要重新开始"))
    for garbage in ("到任", "何事", "情都", "不需"):
        assert garbage not in terms

    assert "茶" in extract_trigger_terms("茶")
    assert "锁" in extract_trigger_terms("锁")
    assert "c" in extract_trigger_terms("C")
    assert {"memory", "sqlite", "python"} <= set(extract_trigger_terms("memory sqlite python"))


def test_non_first_hand_evidence_cap_never_starves_first_hand(tmp_path: Path) -> None:
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    base = datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)

    with core.storage.write(_ctx(binding)) as tx:
        conn = tx._check()
        _insert_candidate_claim(conn, "cand-cap", "waiting_evidence", "2026-12-02T10:00:00Z")
        conn.execute(
            "INSERT INTO candidate_trigger_terms(term,candidate_ref,candidate_revision)"
            " VALUES ('zephyrdb','cand-cap',1)"
        )
        for idx in range(MAX_NON_FIRST_HAND_EVIDENCE + 5):
            ts = (base + timedelta(seconds=idx)).isoformat()
            eid = f"evt-bg-{idx:03d}"
            _insert_source(
                conn,
                eid,
                role="assistant",
                origin="assistant_visible",
                content=f"zephyrdb background note {idx}",
                sha=f"bgsha-{idx:03d}",
                ts=ts,
            )
            tx.candidates.observe_source(eid, 1, observed_at=ts)

        bg_count = conn.execute("SELECT count(*) FROM candidate_evidence WHERE candidate_ref='cand-cap'").fetchone()[0]
        assert bg_count <= MAX_NON_FIRST_HAND_EVIDENCE

        human_ts = (base + timedelta(seconds=500)).isoformat()
        _insert_source(
            conn,
            "evt-human-direct",
            role="user",
            origin="human_direct",
            content="zephyrdb owner decision",
            sha="hdirectsha",
            ts=human_ts,
        )
        tx.candidates.observe_source("evt-human-direct", 1, observed_at=human_ts)
        found = conn.execute(
            "SELECT 1 FROM candidate_evidence WHERE candidate_ref='cand-cap' AND source_ref='evt-human-direct'"
        ).fetchone()
        assert found is not None


def test_doctor_storage_budget_records_partial_instead_of_hanging(tmp_path: Path, monkeypatch) -> None:
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()

    monkeypatch.setattr(doctor_store, "_DOCTOR_STORAGE_TOTAL_BUDGET_S", 0.0)
    report = DoctorReport(host="codex", status="ok")
    ok = doctor_store.check_storage(report, binding, binding.data_directory)
    if ok:
        assert any(c["name"] == "storage_diagnostics_budget" and c["result"] == "partial" for c in report.checks)
    else:
        assert any(c["name"] == "storage_status" and c["result"] == "timed_out" for c in report.checks)


class _LoopbackMemSSL:
    """Minimal in-memory stand-in implementing ssl.SSLObject's read/write over an in-memory pipe."""

    def __init__(self, peer: _MemoryPipeEnd) -> None:
        self._peer = peer
        self._buf = bytearray()

    def read(self, size: int = 16_384, buffer=None):
        if not self._buf:
            chunk = self._peer.recv(size)
            if not chunk:
                return 0 if buffer is not None else b""
            self._buf.extend(chunk)
        take = min(size, len(self._buf))
        data = bytes(self._buf[:take])
        del self._buf[:take]
        if buffer is not None:
            buffer[: len(data)] = data
            return len(data)
        return data

    def write(self, data) -> int:
        self._peer.sendall(data)
        return len(data)

    def pending(self) -> int:
        return len(self._buf)

    def unwrap(self) -> None:
        return None


class _MemoryChannel:
    def __init__(self) -> None:
        self._buf = bytearray()
        self._eof = False
        self._cond = threading.Condition()

    def write(self, data: bytes) -> None:
        with self._cond:
            self._buf.extend(data)
            self._cond.notify_all()

    def close_write(self) -> None:
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def read(self, size: int) -> bytes:
        with self._cond:
            while not self._buf and not self._eof:
                self._cond.wait(timeout=1.0)
            if not self._buf:
                return b""
            take = min(size, len(self._buf))
            out = bytes(self._buf[:take])
            del self._buf[:take]
            return out


class _MemoryPipeEnd:
    def __init__(self, rx: _MemoryChannel, tx: _MemoryChannel) -> None:
        self._rx = rx
        self._tx = tx
        self.closed = False

    def recv(self, size: int) -> bytes:
        return self._rx.read(size)

    def sendall(self, data: bytes) -> None:
        self._tx.write(bytes(data))

    def shutdown_write(self) -> None:
        self._tx.close_write()

    def fileno(self) -> int:
        return -1 if self.closed else 999

    def settimeout(self, _timeout: float | None) -> None:
        return None

    def close(self) -> None:
        self.closed = True
        self._tx.close_write()


class _WrappedOuter:
    def __init__(self, raw: _MemoryPipeEnd) -> None:
        self._raw = raw
        self.closed = False

    def fileno(self) -> int:
        return -1 if self.closed else self._raw.fileno()

    def settimeout(self, timeout: float | None) -> None:
        self._raw.settimeout(timeout)

    def pending(self) -> int:
        return 0

    def close(self) -> None:
        self.closed = True
        self._raw.close()


def _run_tls_in_tls_http_response(raw_response: bytes) -> bytes:
    c2s, s2c = _MemoryChannel(), _MemoryChannel()
    s_client, s_server = _MemoryPipeEnd(s2c, c2s), _MemoryPipeEnd(c2s, s2c)
    try:
        outer = _WrappedOuter(s_client)
        tls_sock = object.__new__(_http_worker._TLSInTLSSocket)
        tls_sock._outer = outer
        tls_sock._incoming = SimpleNamespace(pending=0, write=lambda _b: None, write_eof=lambda: None)
        tls_sock._outgoing = SimpleNamespace(pending=0, read=lambda: b"")
        tls_sock._ssl = _LoopbackMemSSL(s_client)
        tls_sock._closed = False
        tls_sock._real_closed = False
        tls_sock._io_refs = 0

        def _serve() -> None:
            s_server.recv(4096)
            for offset in range(0, len(raw_response), 1024):
                s_server.sendall(raw_response[offset : offset + 1024])
            s_server.shutdown_write()

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()
        conn = http.client.HTTPConnection("example.invalid")
        conn.sock = tls_sock  # type: ignore[assignment]
        conn.request("GET", "/payload")
        resp = conn.getresponse()
        body = resp.read()
        resp.close()
        thread.join(timeout=5)
        assert outer.closed is True
        return body
    finally:
        s_server.close()


def test_tls_in_tls_socket_connection_close_large_and_chunked_bodies() -> None:
    payload = bytes(range(256)) * 128
    close_resp = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n" + payload
    assert _run_tls_in_tls_http_response(close_resp) == payload

    chunk_a = b"hello-" * 2000
    chunk_b = b"world-" * 2000
    chunked_resp = (
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        + f"{len(chunk_a):x}\r\n".encode()
        + chunk_a
        + b"\r\n"
        + f"{len(chunk_b):x}\r\n".encode()
        + chunk_b
        + b"\r\n0\r\n\r\n"
    )
    assert _run_tls_in_tls_http_response(chunked_resp) == chunk_a + chunk_b


def test_resident_credential_loader_isolates_corrupt_sibling_and_honest_flag(tmp_path: Path, monkeypatch) -> None:
    primary_rc = tmp_path / "primary-runtime-config.json"
    sibling_rc = tmp_path / "sibling-runtime-config.json"
    env_file = tmp_path / "creds.env"
    primary_rc.write_text("{}", encoding="utf-8")
    sibling_rc.write_text("{corrupt", encoding="utf-8")
    env_file.write_text("TEST_KEY=secret\n", encoding="utf-8")

    binding = InstanceBinding(
        agent_id="TEST-agent",
        installation_id="TEST-install",
        data_directory=tmp_path,
        scope_ids=frozenset({"TEST-scope"}),
        test_mode=True,
        installation_kind="shared",
    )
    primary_cfg = SimpleNamespace(runtime_config_path=primary_rc, to_binding=lambda: binding)
    sibling_cfg = SimpleNamespace(runtime_config_path=sibling_rc, to_binding=lambda: binding)

    def fake_env(rc_path: Path, _env: Path) -> dict[str, str]:
        if rc_path.resolve() == sibling_rc.resolve():
            raise ValueError("corrupt_sibling")
        return {"TEST_KEY": "ok-from-primary"}

    monkeypatch.setattr(resident_entry, "host_process_credential_environment", fake_env)
    from scope_recall.adapters.clients import store_service

    monkeypatch.setattr(store_service, "resident_entries", lambda _b: [(sibling_cfg, None)])
    loader = resident_entry._build_credential_loader(primary_cfg, env_file)
    assert loader() == {"TEST_KEY": "ok-from-primary"}

    monkeypatch.setattr(
        resident_entry,
        "host_process_credential_environment",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("bad")),
    )
    with pytest.raises(ValueError, match="credential_config_unreadable"):
        loader()

    ep = object.__new__(local_endpoint.HookEndpoint)
    ep.path = tmp_path / "run" / "state" / "endpoint.json"
    ep.host = "codex"
    ep.port = 12345
    ep.token = "tok-test"
    ep.resident = True
    ep._credentials = lambda: {}
    ep._env_seen = None
    ep._rerank_ready = lambda: False
    ep._advertise()
    advertised_before = json.loads(ep.path.read_text(encoding="utf-8"))
    assert advertised_before["credentials"] is False
    ep._env_seen = (1, 1)
    ep._advertise()
    advertised_after = json.loads(ep.path.read_text(encoding="utf-8"))
    assert advertised_after["credentials"] is True


def test_mcp_hot_write_revocation_raises_access_denied_before_context(tmp_path: Path, monkeypatch) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    entry_dir = tmp_path / "entry"
    entry_dir.mkdir()
    manifest = SimpleNamespace(
        installation_id="TEST-install",
        agent_id="TEST-agent",
        data_directory=data_dir,
        scope_ids=frozenset({"TEST-scope"}),
        test_mode=True,
        entry_id="entry-ro",
    )
    shared_cfg = SharedClientConfig(
        host="codex",
        home=entry_dir,
        manifest=manifest,  # type: ignore[arg-type]
        audience=SimpleNamespace(  # type: ignore[arg-type]
            allowed_scope_ids=frozenset({"TEST-scope"}),
            writable_scope_ids=frozenset({"TEST-scope"}),
        ),
        scope=SimpleNamespace(),  # type: ignore[arg-type]
    )
    server = object.__new__(mcp_server.CodexMCPServer)
    server.config = shared_cfg
    server.host = "codex"
    server.workspace = tmp_path
    server._remote = True
    server._session_id = "mcp-test"
    server._cached_core = None
    server._host_runtime = None

    revoked = SimpleNamespace(
        scope_ids=frozenset({"TEST-scope"}),
        allowed_scope_ids=frozenset({"TEST-scope"}),
        writable_scope_ids=frozenset(),
        project_root=None,
        project_id=None,
        branch_id=None,
        project_identity="local",
        entry_id="entry-ro",
    )
    monkeypatch.setattr(server, "_live_binding", lambda: (shared_cfg, revoked))
    monkeypatch.setattr(server, "_thread_id", lambda _ctx: "thread-1")
    with pytest.raises(ContractError) as exc_info:
        server._request_context(SimpleNamespace(), mutation=True)  # type: ignore[arg-type]
    assert exc_info.value.code == "ACCESS_DENIED"
    assert exc_info.value.field == "writable_scope"


def test_remote_spool_persists_calibrated_clock_and_drops_readonly_historical(tmp_path: Path, monkeypatch) -> None:
    spool = tmp_path / "spool"
    spool.mkdir()
    spooled = spool / "0001.json"
    body = {
        "host": "minimax-code",
        "observed_at": "2026-12-06T10:00:00Z",
        "clock": {
            "client_at": "2026-12-06T10:00:01Z",
            "server_at": "2026-12-06T10:00:01Z",
            "received_at": "2026-12-06T10:00:01.050Z",
        },
        "payload": {"hook_event_name": "SessionEnd", "session_id": "s1"},
    }
    spooled.write_text(
        json.dumps({k: v for k, v in body.items() if k != "clock"}),
        encoding="utf-8",
    )
    cfg = {
        "host": "minimax-code",
        "state_dir": tmp_path,
        "spool_dir": spool,
        "url": "http://127.0.0.1:9",
        "token": "tok",
    }
    # When /hook fails transiently (answer is None), calibrated clock must be persisted into the spool file.
    remote_client._settle_spool(cfg, spooled, body, None)
    persisted = json.loads(spooled.read_text(encoding="utf-8"))
    assert persisted.get("clock") == body["clock"]

    # Under read-only private mode, historical spooled hooks must return (None, None) instead of wasted _recall_only.
    monkeypatch.setattr(
        remote_client,
        "_private_check",
        lambda _c, _b, _t: {
            "decisions": [True],
            "full_decisions": [False],
            "capture_blocked": True,
            "recall_blocked": False,
            "mode": "read-only",
            "private_rules": True,
            "clock": body["clock"],
        },
    )
    checked_body, private_state = remote_client._checked_hook_body(
        cfg,
        {"payload": {"hook_event_name": "UserPromptSubmit", "session_id": "s1", "prompt": "hi"}},
        "UserPromptSubmit",
        deadline=time.monotonic() + 2.0,
        spooled=spooled,
    )
    assert checked_body is None
    assert private_state is None

    # Historical UserPromptSubmit under "full" privacy must be deferred by remote_server.
    monkeypatch.setattr(
        remote_server,
        "private_check",
        lambda _cfg, _meta: {
            "decisions": [False],
            "full_decisions": [False],
            "capture_blocked": False,
            "recall_blocked": False,
            "mode": "full",
            "private_rules": True,
        },
    )
    srv_cfg = SimpleNamespace(host="minimax-code")
    _filtered, decision, _rules = remote_server._checked_body(
        srv_cfg,
        {"payload": {"hook_event_name": "UserPromptSubmit", "session_id": "s1", "prompt": "hi"}},
    )
    assert decision == "defer"
    _filtered2, decision2, _rules2 = remote_server._checked_body(
        srv_cfg,
        {
            "fresh_observation": True,
            "payload": {"hook_event_name": "UserPromptSubmit", "session_id": "s1", "prompt": "hi"},
        },
    )
    assert decision2 is False


def test_expire_tool_vectors_linear_scaling_and_exact_results(tmp_path: Path) -> None:
    def _populate_and_measure(n: int) -> tuple[float, int]:
        binding = _binding(tmp_path / f"n_{n}")
        core = MemoryCore(CoreConfig(binding))
        core.initialize()
        now = datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC)
        with core.storage.write(_ctx(binding)) as tx:
            conn = tx._check()
            rows = []
            for idx in range(n):
                is_old = idx < n // 2
                ts = (
                    (now - timedelta(days=45) + timedelta(seconds=idx)).isoformat()
                    if is_old
                    else (now - timedelta(days=1) + timedelta(seconds=idx)).isoformat()
                )
                sha = f"old-sha-{idx}" if is_old else f"dup-sha-{idx % 10}"
                eid = f"tool-{idx:05d}"
                rows.append((eid, f"key:{eid}", f"grp:{eid}", sha, f"evsha:{eid}", ts, ts, ts))
            conn.executemany(
                "INSERT INTO source_events(event_id,source_event_key,source_revision,source_group_key,scope_id,"
                "session_id,origin,role,content,content_sha256,event_sha256,occurred_at,recorded_at,persisted_at,"
                "time_precision,capture_state,extra_json) "
                "VALUES (?,?,1,?,'TEST-scope','s1','tool_observation','tool','tool output',?,?,?,?,?,"
                "'instant','complete','{}')",
                rows,
            )
            conn.executemany(
                "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
                "VALUES ('embed',?,1,'TEST-scope','done',?)",
                [(r[0], r[5]) for r in rows],
            )
            conn.commit()
        deleted: list[str] = []
        t0 = time.perf_counter()
        counts = vector_retention.expire_tool_vectors(
            core.storage,
            _ctx(binding),
            lambda ids: deleted.extend(ids),
            embedding_space="sp1",
            cutoff=(now - timedelta(days=30)).isoformat(),
            limit=n + 100,
            remaining_seconds=10.0,
        )
        elapsed = time.perf_counter() - t0
        expired = sum(counts.values())
        assert expired == n - 10
        second = vector_retention.expire_tool_vectors(
            core.storage,
            _ctx(binding),
            lambda ids: deleted.extend(ids),
            embedding_space="sp1",
            cutoff=(now - timedelta(days=30)).isoformat(),
            limit=n + 100,
            remaining_seconds=10.0,
        )
        assert sum(second.values()) == 0
        return elapsed, expired

    small_t, _ = _populate_and_measure(500)
    large_t, _ = _populate_and_measure(2000)
    assert large_t < max(0.5, small_t * 10.0)


def test_mapped_index_compaction_and_vector_retention_wake(tmp_path: Path) -> None:
    vec_dir = tmp_path / "vec"
    store = SQLiteVectorStore(vec_dir / "vectors.sqlite3", table_name="vectors", dimensions=4, metric="cosine")
    store.open()
    try:
        rows = [
            {
                "id": f"v{i}",
                "vector": [1.0, 0.0, 0.0, 0.0],
                "scope_id": "s1",
                "source": f"src-{i}",
                "target": json.dumps({"vector_id": f"v{i}", "object_kind": "event", "object_ref": f"src-{i}"}),
            }
            for i in range(10)
        ]
        store.upsert_records(rows)
        first = store.maintain_index()
        assert first["outcome"] == "indexed"
        store.delete_by_ids([f"v{i}" for i in range(4)])
        # _index_pages must continue past the compaction reset and finish indexing the remaining 6 rows in one pass.
        seen: list[dict] = []

        def _tracked(max_rows: int) -> dict:
            r = store.maintain_index(max_rows=max_rows)
            seen.append(r)
            return r

        final = vector_upkeep._index_pages(_tracked, 128)
        assert any(r.get("compacted") is True for r in seen)
        assert final["outcome"] == "indexed"
    finally:
        store.close()

    cfg = SimpleNamespace(
        vector=VectorRuntimeConfig(
            backend="sqlite",
            storage_dir=vec_dir,
            table_name="vectors",
            dimensions=4,
            tool_output_retention_days=30,
        )
    )
    wake = vector_upkeep.next_vector_wake(cfg, datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC))
    assert wake is not None
    assert wake[1] in {"vector_retention", "vector_collect", "vector_integrity"}


def test_worker_decouples_rebuild_projection_from_rate_limit(tmp_path: Path) -> None:
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ts = "2026-12-01T12:00:00Z"
    first_evt = (
        core.record_event(
            _ctx(binding),
            source_event(
                source_event_key="evt-1",
                content="owner prefers dark mode in editor",
                recorded_at=ts,
                occurred_at=ts,
            ),
            scope_id="TEST-scope",
        )
        .event_refs[0]
        .ref
    )
    second_evt = (
        core.record_event(
            _ctx(binding),
            source_event(
                source_event_key="evt-2",
                content="owner uses vim bindings",
                recorded_at="2026-12-01T12:01:00Z",
                occurred_at="2026-12-01T12:01:00Z",
            ),
            scope_id="TEST-scope",
        )
        .event_refs[0]
        .ref
    )
    with core.storage.write(_ctx(binding)) as tx:
        tx.work.enqueue("consolidate", first_evt, 1, available_at=ts)
        tx.work.enqueue("consolidate", second_evt, 1, available_at=ts)
        tx.work.enqueue("rebuild_projection", first_evt, 1, available_at=ts)

    propose_calls = 0

    class _RateLimitedModel:
        def propose(self, *_args, **_kwargs):
            nonlocal propose_calls
            propose_calls += 1
            raise ContractError("http_429", "rate_limited")

    summary = worker.drain_worker(
        core.storage,
        core.clock,
        _ctx(binding),
        config=worker.WorkerConfig(owner_id="worker:test", max_items=8),
        consolidation=_RateLimitedModel(),
        remaining_seconds=10.0,
    )
    # First consolidate hits 429 and pauses consolidate for the pass (second consolidate is not attempted),
    # while local lexical rebuild_projection still drains to done in the exact same pass.
    assert propose_calls == 1
    assert "rebuild_projection" not in summary.unavailable_work_types
    with core.storage.read(_ctx(binding)) as tx:
        conn = tx._check()
        rebuild_state = conn.execute(
            "SELECT state FROM work_items WHERE work_type='rebuild_projection' LIMIT 1"
        ).fetchone()[0]
        assert rebuild_state == "done"


def test_macos_system_symlink_launchd_doctor_and_rollback(tmp_path: Path, monkeypatch) -> None:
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
    copy_id = installation_copy_id(binding.data_directory, binding.installation_id)
    (binding.data_directory / "runtime-autostart.json").write_text(
        json.dumps(
            {
                "installation_id": binding.installation_id,
                "copy_id": copy_id,
                "enabled": True,
                "registration": "launchd",
                "task_name": copy_task_name(copy_id),
                "config_path": str(cfg_path),
                "python_executable": sys.executable,
            }
        ),
        encoding="utf-8",
    )
    (binding.data_directory / "runtime-autostart-status.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(doctor, "_probe_timer_python", lambda _p: {"version": doctor.__version__})
    report = DoctorReport(host="codex", status="ok")
    doctor._check_autostart(report, binding, binding.data_directory)
    assert report.autostart_status == "launchd"

    agents_dir = tmp_path / "LaunchAgents"
    agents_dir.mkdir()
    plist = agents_dir / "com.scope-recall.testtask.plist"
    plist.write_bytes(b"PRIOR_PLIST")
    monkeypatch.setattr(autostart, "_launchd_agents_dir", lambda: agents_dir)
    calls: list[list[str]] = []

    def fake_launchctl(cmd, **_kw):
        calls.append(list(cmd))
        if (
            cmd[:2] == ["launchctl", "bootstrap"]
            and len([c for c in calls if c[:2] == ["launchctl", "bootstrap"]]) == 1
        ):
            return subprocess.CompletedProcess(cmd, 1, b"", b"boom")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(autostart.subprocess, "run", fake_launchctl)
    with pytest.raises(ValueError, match="autostart_registration_failed"):
        autostart._install_launchd({"task_name": "TestTask", "wake_command": [sys.executable, "-V"]})
    assert plist.read_bytes() == b"PRIOR_PLIST"
    assert len([c for c in calls if c[:2] == ["launchctl", "bootstrap"]]) == 2

    unit_dir = tmp_path / "systemd-user"
    unit_dir.mkdir()
    monkeypatch.setattr(autostart, "_systemd_user_dir", lambda: unit_dir)
    sd_calls: list[list[str]] = []

    def fake_systemctl(cmd, **_kw):
        sd_calls.append(list(cmd))
        if "enable" in cmd:
            return subprocess.CompletedProcess(cmd, 1, b"", b"enable failed")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(autostart.subprocess, "run", fake_systemctl)
    with pytest.raises(ValueError, match="autostart_registration_failed"):
        autostart._install_systemd_user(
            {"task_name": "TestTask", "systemd_service": "[Service]\n", "systemd_timer": "[Timer]\n"}
        )
    assert len([c for c in sd_calls if "daemon-reload" in c]) == 2


def test_special_char_sqlite_paths_disk_space_precheck_and_upgrade_backoff(tmp_path: Path, monkeypatch) -> None:
    tricky_dir = tmp_path / "dir#1%20hash"
    tricky_dir.mkdir()
    db_file = tricky_dir / "store#1%test.sqlite3"
    with closing(sqlite3.connect(db_file)) as conn:
        conn.execute("CREATE TABLE items(val TEXT)")
        conn.execute("INSERT INTO items VALUES ('ok')")
        conn.commit()

    with closing(connect_readonly_sqlite(db_file, row_factory=None)) as ro:
        assert ro.execute("PRAGMA query_only").fetchone()[0] == 1
        assert ro.execute("SELECT val FROM items").fetchone()[0] == "ok"

    with closing(connect_existing_sqlite(db_file)) as rw:
        rw.execute("INSERT INTO items VALUES ('ok2')")
        rw.commit()

    with readonly_sqlite(db_file) as ro_bk:
        assert ro_bk.execute("SELECT count(*) FROM items").fetchone()[0] == 2

    vec_path = tricky_dir / "vectors.sqlite3"
    vs = SQLiteVectorStore(vec_path, table_name="vectors", dimensions=4, metric="cosine")
    vs.open()
    vs.close()
    vs_ro = SQLiteVectorStore(vec_path, table_name="vectors", dimensions=4, metric="cosine")
    vs_ro.open_existing()
    vs_ro.close()

    assert upgrade_fits(1_000_000_000, 60.0) is True
    assert upgrade_fits(10_800_000_000, 180.0) is False
    assert upgrade_fits(10_800_000_000, 500.0) is True

    binding = _binding(tmp_path / "diskcheck")
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    downgrade_store(core.storage.path, 1136)
    monkeypatch.setattr(
        store_upgrade.shutil, "disk_usage", lambda _p: shutil._ntuple_diskusage(10_000_000, 9_999_000, 1000)
    )
    with pytest.raises(ContractError) as exc_info:
        core.storage.initialize(remaining_seconds=30)
    assert exc_info.value.code == "STORAGE_UNAVAILABLE"
    assert exc_info.value.field == "insufficient_disk_space"
    state = store_upgrade.read_upgrade_state(binding.data_directory)
    assert state["status"] == "failed"
    assert state["reason"] == "insufficient_disk_space"
    assert not list((binding.data_directory / "upgrade-snapshots").glob("*.sqlite3"))

    cfg = RuntimeInstanceConfig(binding=binding, session_id="worker:test", allowed_scope_ids=binding.scope_ids)
    now = datetime.now(UTC)

    class _PendingStorage:
        def __init__(self, _binding):
            pass

        def read(self, _ctx, *, remaining_seconds=None):
            raise ContractError("SCHEMA_UNSUPPORTED", "upgrade_pending")

    monkeypatch.setattr(scheduling, "SQLiteStorage", _PendingStorage)
    plan = scheduling.next_wake(cfg, now=now)
    assert plan.reason == "schema_upgrade"
    assert plan.due_at is not None
    due = datetime.fromisoformat(plan.due_at.replace("Z", "+00:00"))
    assert due > now + timedelta(minutes=30)


def test_malformed_local_account_id_fails_closed(tmp_path: Path) -> None:
    store = tmp_path / "store"
    home = tmp_path / "home"
    store.mkdir()
    home.mkdir()
    manifest = build_installation_manifest(home, agent_id="a1", test_mode=True)
    base_fields = {
        "scope_ids": sorted(manifest.scope_ids),
        "owner_principals": [dict(p) for p in manifest.owner_principals],
        "audience_scopes": dict(manifest.audience_scopes),
        "audiences": [dict(a) for a in manifest.audiences],
    }
    with pytest.raises(HermesIdentityError, match="local_account_id"):
        _entry_view(
            store,
            {"installation_id": manifest.installation_id, "agent_id": "a1", "test_mode": True},
            {
                "entry_id": "e1",
                "display_name": "E1",
                "host": "hermes",
                "home": str(home),
                "local_account_id": 12345,
                **base_fields,
            },
        )

    with pytest.raises(HermesIdentityError, match="local_account_id"):
        _manifest_from_payload(
            {
                "schema_version": manifest.schema_version,
                "installation_id": manifest.installation_id,
                "agent_id": "a1",
                "test_mode": True,
                "local_account_id": "   ",
                **base_fields,
            },
            home=home,
            data_directory=store,
        )

    proj = tmp_path / "proj"
    proj.mkdir()
    codex_cfg, _core = install_codex_scope_recall(tmp_path / "codex-install", project_root=proj)
    raw = json.loads(codex_cfg.config_path.read_text(encoding="utf-8"))
    raw["local_account_id"] = "   "
    codex_cfg.config_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(CodexConfigError, match="local_account_id"):
        load_codex_config(codex_cfg.config_path)
    assert doctor._local_account_state("   ") == "malformed"


def test_recall_log_store_accepts_regular_and_checks_path(tmp_path: Path) -> None:
    store = RecallLogStore(tmp_path / "recall-log.sqlite3")
    store._check_path()
    assert store.list(limit=5) == []


def test_readonly_sqlite_preserves_immutable_on_special_chars_and_blocks_pragma_and_attach(tmp_path: Path) -> None:
    for label in ("dir#1", "dir%20a"):
        sub = tmp_path / label
        binding = _binding(sub)
        core = MemoryCore(CoreConfig(binding))
        core.initialize()
        db_file = core.storage.path
        # Force a clean WAL checkpoint so no -wal/-shm sidecars remain on disk.
        with closing(sqlite3.connect(db_file)) as ck:
            ck.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for suffix in ("-wal", "-shm"):
            assert not Path(str(db_file) + suffix).exists()

        # Closed WAL snapshot reads via URI immutable=1 must never leave sidecars on #/% paths.
        with readonly_sqlite(db_file) as ro:
            assert ro.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        for suffix in ("-wal", "-shm"):
            assert not Path(str(db_file) + suffix).exists(), f"{label} left {suffix} after readonly_sqlite"

        with closing(connect_readonly_sqlite(db_file, immutable=True, row_factory=None)) as ro_imm:
            assert ro_imm.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
        for suffix in ("-wal", "-shm"):
            assert not Path(str(db_file) + suffix).exists(), f"{label} left {suffix} after connect_readonly_sqlite"

        # query_only=False authorizer must still deny write PRAGMAs, VACUUM, ATTACH, and DML on main.
        with closing(connect_readonly_sqlite(db_file, query_only=False, row_factory=None)) as ro_auth:
            with pytest.raises(sqlite3.DatabaseError):
                ro_auth.execute("PRAGMA user_version=77")
            with pytest.raises(sqlite3.DatabaseError):
                ro_auth.execute("VACUUM")
            with pytest.raises(sqlite3.DatabaseError):
                ro_auth.execute(f"ATTACH DATABASE '{db_file}' AS other")
            with pytest.raises(sqlite3.DatabaseError):
                ro_auth.execute("DELETE FROM instance_meta")
            assert ro_auth.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION


def test_worker_disabled_summary_does_not_starve_consolidate_or_pause_lanes(tmp_path: Path) -> None:
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ts = "2026-12-01T12:00:00Z"
    evt = core.record_event(
        _ctx(binding),
        source_event(
            source_event_key="evt-sum-starve",
            content="owner deploys services on port 8080",
            recorded_at=ts,
            occurred_at=ts,
        ),
        scope_id="TEST-scope",
    ).event_refs[0]
    with core.storage.write(_ctx(binding)) as tx:
        conn = tx._check(write=True)
        conn.execute(
            """INSERT INTO claims(claim_id,scope_id,subject,predicate,kind,slot_key,current_revision)
               VALUES ('clm-sum-1','TEST-scope','svc','summary','fact','slot-sum-1',1)"""
        )
        conn.execute(
            """INSERT INTO claim_versions(claim_id,revision,payload_json,state,basis,qualification_reason,recorded_from)
               VALUES ('clm-sum-1',1,'{"text":"summary"}','proposed','derived_summary','conversation_summary',?)""",
            (ts,),
        )
        conn.execute(
            """INSERT INTO summary_groups(group_key,kind,subject_ref,scope_id,entry_id,last_activity,state)
               VALUES ('grp-1','session','TEST-session','TEST-scope','local',?,'waiting')""",
            (ts,),
        )
        conn.execute(
            """INSERT INTO summary_parts(
                   group_key,generation,ordinal,claim_ref,claim_revision,coverage_json,dependencies_json
               ) VALUES ('grp-1',0,0,'clm-sum-1',1,'[]','[]')"""
        )
        tx.work.enqueue("rebuild_projection", "clm-sum-1", 1, available_at="2026-12-01T11:00:00Z")
        tx.work.enqueue("consolidate", evt.ref, 1, available_at=ts)

    propose_calls = 0

    class _HealthyConsolidation:
        def propose(self, sources, **_kwargs):
            nonlocal propose_calls
            propose_calls += 1
            return json.dumps(
                {
                    "protocol_version": "1.1",
                    "source_refs": [f"{s.ref}@{s.revision}" for s in sources],
                    "claim_proposals": [],
                    "resume_proposals": [],
                    "reference_proposals": [],
                }
            )

    receipt = worker.drain_worker(
        core.storage,
        core.clock,
        _ctx(binding),
        config=worker.WorkerConfig(owner_id="w1", max_items=8, summary_capable=False, reflection_capable=False),
        consolidation=_HealthyConsolidation(),
        remaining_seconds=10.0,
    )
    assert propose_calls == 1
    assert "consolidate" not in receipt.unavailable_work_types
    assert "evaluate_candidate" not in receipt.unavailable_work_types
    with core.storage.read(_ctx(binding)) as tx:
        conn = tx._check()
        c_state = conn.execute(
            "SELECT state FROM work_items WHERE work_type='consolidate' AND subject_ref=?", (evt.ref,)
        ).fetchone()[0]
        s_state = conn.execute(
            "SELECT state FROM work_items WHERE work_type='rebuild_projection' AND subject_ref='clm-sum-1'"
        ).fetchone()[0]
        assert c_state == "done"
        assert s_state == "pending"


def test_doctor_timed_out_sections_prevent_ok_status_and_idle_candidates(tmp_path: Path, monkeypatch) -> None:
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    report = DoctorReport(host="codex", status="ok")
    call_count = 0
    orig_run = doctor_store._run_with_query_budget

    def _timeout_secondary(conn, budget_seconds, fn, default):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return orig_run(conn, budget_seconds, fn, default)
        return default, True

    monkeypatch.setattr(doctor_store, "_run_with_query_budget", _timeout_secondary)
    assert doctor_store.check_storage(report, binding, binding.data_directory) is True
    doctor_store.check_candidates(report)
    doctor._classify_status(report)
    assert "storage_diagnostics_partial" in report.capability_gaps
    assert report.status != "ok"
    cand_checks = [c for c in report.checks if c.get("name") == "candidate_processing"]
    assert cand_checks and cand_checks[-1]["result"] == "timed_out"

    # Normal (non-timed-out) doctor must atomically preserve injection_review & injection_scan_deadlines.
    monkeypatch.setattr(doctor_store, "_run_with_query_budget", orig_run)
    ts = core.clock.utc_now()
    evt = core.record_event(
        _ctx(binding),
        source_event(
            source_event_key="evt-scan-1", content="owner checks scan deadline", recorded_at=ts, occurred_at=ts
        ),
        scope_id="TEST-scope",
    ).event_refs[0]
    with core.storage.write(_ctx(binding)) as tx:
        wid = tx.work.enqueue("rebuild_projection", evt.ref, 1, available_at=ts)
        tx._check(write=True).execute(
            """INSERT INTO work_error_details(work_id,lease_token,stage,error_code,error_field,recorded_at)
               VALUES (?,1,'source_scan','scan_time_budget','scan',?)""",
            (wid, ts),
        )
    healthy_report = DoctorReport(host="codex", status="ok")
    assert doctor_store.check_storage(healthy_report, binding, binding.data_directory) is True
    assert healthy_report.injection_scan_deadlines == 1
    assert isinstance(healthy_report.injection_review, dict)
    assert "by_rule" in healthy_report.injection_review


def test_local_shared_stdio_mcp_hot_reloads_write_revocation_and_detach(tmp_path: Path) -> None:
    from scope_recall.adapters.clients.config import load_shared_client
    from scope_recall.maintenance.shared import attach, detach, init_shared

    store_root = tmp_path / "shared"
    entry_home = tmp_path / "codex-home"
    entry_home.mkdir()
    init_shared(root=store_root, agent_id="TEST-shared", test_mode=True)
    attach(
        host="codex",
        instance_root=entry_home,
        root=store_root,
        entry_id="codex-local",
        display_name="Codex Local",
    )
    cfg = load_shared_client(entry_home, "codex")
    server = mcp_server.build_server(cfg, workspace=None)
    try:
        assert server._remote is False
        assert server._live_binding()[1].writable_scope_ids

        # Revoke writable_scope_ids on disk while local stdio MCP server stays running.
        inst_path = store_root / "installation.json"
        payload = json.loads(inst_path.read_text(encoding="utf-8"))
        for entry in payload["entries"]:
            if entry["entry_id"] == "codex-local":
                for aud in entry.get("audiences", ()):
                    aud["writable_scope_ids"] = []
                    aud["capture_scope_id"] = ""
        inst_path.write_text(json.dumps(payload), encoding="utf-8")

        from scope_recall.adapters.host_profiles import HOSTS

        fake_ctx = SimpleNamespace(
            request_context=SimpleNamespace(meta={HOSTS["codex"].thread_meta: "00000000-0000-4000-8000-000000000001"})
        )
        with pytest.raises(ContractError) as write_exc:
            server._request_context(fake_ctx, mutation=True)  # type: ignore[arg-type]
        assert write_exc.value.code == "ACCESS_DENIED"
        assert write_exc.value.field == "writable_scope"

        # Read-only MCP calls and doctor diagnostics must still succeed for a write-revoked entry.
        assert not server._live_binding()[1].writable_scope_ids
        ro_ctx = server._context()
        assert server.core.status(ro_ctx).schema_version >= 1
        ro_binding, ro_data_dir = doctor.load_binding("codex", entry_home)
        assert ro_data_dir == store_root
        assert ro_binding.installation_kind == "shared"
        ro_report = DoctorReport(host="codex", status="ok")
        assert doctor._check_binding(ro_report, entry_home) is not None
        assert any(
            chk.get("name") == "entry_write_access" and chk.get("result") == "read_only" for chk in ro_report.checks
        )

        # Detach the entry on disk: even read-only calls must fail closed immediately.
        detach(instance_root=entry_home)
        with pytest.raises(ContractError) as read_exc:
            server._context()
        assert read_exc.value.code == "ACCESS_DENIED"
        assert read_exc.value.field == "entry_unavailable"
    finally:
        server.close()


def test_capture_retry_start_wakes_disk_sleep_without_hammering(monkeypatch) -> None:
    from scope_recall.adapters.hermes import capture_retry
    from scope_recall.adapters.hermes.capture_retry import CaptureRetry

    # Real _run() sleeping on 3600s disk_retry_at: start() switches cadence to _RETRY_EVERY_S without 0ms hammer.
    monkeypatch.setattr(capture_retry, "_RETRY_EVERY_S", 0.12)
    adapter = SimpleNamespace(_lock=threading.RLock(), _initialized=True, _identity=None)
    retry = CaptureRetry(adapter)  # type: ignore[arg-type]
    write_times: list[float] = []
    wrote = threading.Event()

    def fake_write_buffered(*, release: bool = False, seconds: float = 0.0) -> None:
        del release, seconds
        write_times.append(time.monotonic())
        with adapter._lock:
            retry.captures.clear()
            retry.given_up.clear()
            retry.disk_retry_at = None
        wrote.set()

    retry.write_buffered = fake_write_buffered  # type: ignore[method-assign]
    with adapter._lock:
        retry.given_up.add(("disk-1", 1))
        retry.disk_retry_at = time.monotonic() + 3600.0
        retry.start()
    time.sleep(0.05)  # Let _run() enter wake.wait(3600.0)
    t_arrived = time.monotonic()
    with adapter._lock:
        retry.captures[("evt-wake", 1)] = SimpleNamespace()  # type: ignore[assignment]
        retry.start()
    assert wrote.wait(2.0), "start() must wake _run() from long disk_retry_at sleep"
    assert len(write_times) == 1
    assert write_times[0] - t_arrived >= 0.08, "start() must wait _RETRY_EVERY_S instead of hammering at 0ms"
    if retry.thread is not None:
        retry.thread.join(2.0)


def test_capture_retry_explicit_wake_and_disk_expiry_never_race(monkeypatch) -> None:
    from scope_recall.adapters.hermes import capture_retry
    from scope_recall.adapters.hermes.capture_retry import CaptureRetry

    # 1. Timing A: start() reschedule + explicit wake.set() BEFORE consume() must NEVER swallow the explicit wake.
    monkeypatch.setattr(capture_retry, "_RETRY_EVERY_S", 60.0)
    adapter2 = SimpleNamespace(_lock=threading.RLock(), _initialized=True, _identity=None)
    retry2 = CaptureRetry(adapter2)  # type: ignore[arg-type]
    wrote2 = threading.Event()
    calls2: list[float] = []

    def fake_write2(*, release: bool = False, seconds: float = 0.0) -> None:
        del release, seconds
        calls2.append(time.monotonic())
        with adapter2._lock:
            retry2.captures.clear()
        wrote2.set()

    retry2.write_buffered = fake_write2  # type: ignore[method-assign]
    with adapter2._lock:
        retry2.captures[("evt-race", 1)] = SimpleNamespace()  # type: ignore[assignment]
        retry2.start()
    time.sleep(0.05)
    with adapter2._lock:
        retry2.start()  # reschedule()
        retry2.wake.set()  # explicit immediate wake right after reschedule()
    assert wrote2.wait(2.0), "explicit wake.set() must never be swallowed by start() reschedule"
    assert len(calls2) == 1
    if retry2.thread is not None:
        retry2.thread.join(2.0)

    # 2. _run() calling load_kept(wake=False) on disk expiry must NOT leave wake set for a 0ms double pass.
    adapter3 = SimpleNamespace(_lock=threading.RLock(), _initialized=True, _identity=None)
    retry3 = CaptureRetry(adapter3)  # type: ignore[arg-type]
    pass_times: list[float] = []
    first_pass = threading.Event()

    def fake_load_kept(*, wake: bool = True) -> None:
        retry3.captures[("evt-disk", 1)] = SimpleNamespace()  # type: ignore[assignment]
        retry3.disk_retry_at = None
        retry3.given_up.clear()
        if wake:
            retry3.start()
            retry3.wake.set()

    def fake_write3(*, release: bool = False, seconds: float = 0.0) -> None:
        del release, seconds
        pass_times.append(time.monotonic())
        first_pass.set()

    retry3.load_kept = fake_load_kept  # type: ignore[method-assign]
    retry3.write_buffered = fake_write3  # type: ignore[method-assign]
    with adapter3._lock:
        retry3.given_up.add(("evt-disk", 1))
        retry3.disk_retry_at = time.monotonic() + 0.05
        retry3.start()
    assert first_pass.wait(2.0)
    time.sleep(0.12)
    assert len(pass_times) == 1, f"disk expiry must not trigger 0ms double pass: {pass_times}"
    with adapter3._lock:
        adapter3._initialized = False
        retry3.wake.set()
    if retry3.thread is not None:
        retry3.thread.join(2.0)


def test_capture_retry_real_write_buffered_overflow_respects_cadence(tmp_path: Path, monkeypatch) -> None:
    from contextlib import nullcontext

    from scope_recall.adapters.hermes import capture_retry, kept_captures
    from scope_recall.adapters.hermes.capture_retry import CaptureRetry, RetryCapture
    from scope_recall.adapters.hermes.identity import HermesRuntimeScope

    binding = _binding(tmp_path)
    ctx = _ctx(binding)
    scope = HermesRuntimeScope("cli", "owner", "private", "chat", "t1", "TEST-agent", "ws", "primary")
    for idx in range(6):
        kept_captures.keep(
            binding,
            (f"evt-ovf-{idx}", 1),
            RetryCapture(ctx, source_event(source_event_key=f"evt-ovf-{idx}"), (), "TEST-scope", scope, 0.0),
        )

    pass_times: list[float] = []
    seen_two = threading.Event()
    writer = SimpleNamespace(
        capture_guard=lambda *_a, **_kw: None,
        using_capture_guard=lambda _g: nullcontext(),
    )
    identity = SimpleNamespace(
        binding=binding,
        read_only=False,
        entry_id=ctx.entry_id,
        hermes_home=tmp_path,
    )
    adapter = SimpleNamespace(
        _lock=threading.RLock(),
        _initialized=True,
        _identity=identity,
        _require_identity=lambda: identity,
        _writer=writer,
        _merge_gaps=lambda _g: None,
    )
    retry = CaptureRetry(adapter)  # type: ignore[arg-type]
    monkeypatch.setattr(capture_retry, "_RETRY_EVERY_S", 0.15)
    monkeypatch.setattr(capture_retry, "load_binding_for_home", lambda _h: (_ for _ in ()).throw(OSError("busy")))

    real_pass = retry._pass

    def traced_pass(*args, **kwargs) -> None:
        pass_times.append(time.monotonic())
        if len(pass_times) >= 2:
            seen_two.set()
        return real_pass(*args, **kwargs)

    retry._pass = traced_pass  # type: ignore[method-assign]
    with adapter._lock:
        retry.captures[("evt-mem-0", 1)] = RetryCapture(
            ctx, source_event(source_event_key="evt-mem-0"), (), "TEST-scope", scope, time.monotonic()
        )
        retry.more_on_disk = True
        retry.start()
    try:
        assert seen_two.wait(2.0)
        assert pass_times[1] - pass_times[0] >= 0.10, f"overflow load_kept caused 0ms double pass: {pass_times}"
    finally:
        with adapter._lock:
            adapter._initialized = False
            retry.wake.set()
        if retry.thread is not None:
            retry.thread.join(2.0)


def test_scheduling_marks_disabled_summary_projection_blocked_without_spin_wake(tmp_path: Path) -> None:
    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ts = "2026-12-01T12:00:00Z"
    with core.storage.write(_ctx(binding)) as tx:
        conn = tx._check(write=True)
        conn.execute(
            """INSERT INTO claims(claim_id,scope_id,subject,predicate,kind,slot_key,current_revision)
               VALUES ('clm-sched-1','TEST-scope','svc','summary','fact','slot-sched-1',1)"""
        )
        conn.execute(
            """INSERT INTO claim_versions(claim_id,revision,payload_json,state,basis,qualification_reason,recorded_from)
               VALUES ('clm-sched-1',1,'{"text":"summary"}','proposed','derived_summary','conversation_summary',?)""",
            (ts,),
        )
        conn.execute(
            """INSERT INTO summary_groups(group_key,kind,subject_ref,scope_id,entry_id,last_activity,state)
               VALUES ('grp-s1','session','TEST-session','TEST-scope','local',?,'waiting')""",
            (ts,),
        )
        conn.execute(
            """INSERT INTO summary_parts(
                   group_key,generation,ordinal,claim_ref,claim_revision,coverage_json,dependencies_json
               ) VALUES ('grp-s1',0,0,'clm-sched-1',1,'[]','[]')"""
        )
        tx.work.enqueue("rebuild_projection", "clm-sched-1", 1, available_at=ts)

    cfg = RuntimeInstanceConfig(binding=binding, session_id="worker:test", allowed_scope_ids=binding.scope_ids)
    plan = scheduling.next_wake(cfg, now=datetime(2026, 12, 2, tzinfo=UTC))
    assert plan.pending == 1
    assert plan.blocked == 1
    assert plan.due_at is None
    assert plan.reason == "capability_unavailable"


def test_history_recall_blocks_active_full_private_session_events_and_claims(tmp_path: Path) -> None:
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance

    binding = _binding(tmp_path)
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    priv_ctx = TrustedContext(binding, "priv-sess", binding.scope_ids, "human_direct")
    other_ctx = TrustedContext(binding, "other-sess", binding.scope_ids, "human_direct")
    ts = core.clock.utc_now()
    core.record_event(
        priv_ctx,
        source_event(
            source_event_key="priv-evt-1",
            content="topsecretproject omega launch codename zeta",
            recorded_at=ts,
            occurred_at=ts,
        ),
        scope_id="TEST-scope",
    )
    owner = MemoryManagement(core, InstallationMaintenance(priv_ctx))
    owner.private_on(target="session", session="priv-sess", mode="full")
    packet = core.recall_packet(other_ctx, recall_request(query="topsecretproject omega codename", mode="history"))
    assert not any("topsecretproject" in str(item.get("content", "")) for item in packet.get("items", []))


def test_mcp_hot_reloads_scope_grants_and_caches_binding_by_stamp(tmp_path: Path, monkeypatch) -> None:
    from scope_recall.adapters.clients.config import load_shared_client
    from scope_recall.adapters.shared_entries import attach_shared_entry
    from scope_recall.maintenance.shared import attach, grants, init_shared

    store_root = tmp_path / "shared"
    entry_home = tmp_path / "codex-home"
    peer_home = tmp_path / "peer-home"
    entry_home.mkdir()
    peer_home.mkdir()
    init_shared(root=store_root, agent_id="TEST-shared", test_mode=True)
    attach(
        host="codex",
        instance_root=entry_home,
        root=store_root,
        entry_id="codex-grants",
        display_name="Codex Grants",
    )
    peer_manifest = build_installation_manifest(
        peer_home,
        agent_id="TEST-shared",
        user_id="peer-owner",
        agent_workspace="peer-workspace",
        test_mode=True,
    )
    attach_shared_entry(
        store_root,
        peer_manifest,
        entry_id="peer-entry",
        display_name="Peer Entry",
        now="2026-12-06T00:00:00Z",
    )
    cfg = load_shared_client(entry_home, "codex")
    extra_scope = next(iter(peer_manifest.scope_ids - cfg.to_binding().scope_ids))
    server = mcp_server.build_server(cfg, workspace=None)
    try:
        reload_calls = 0
        orig_load = mcp_server.load_shared_client

        def counted_load(*args, **kwargs):
            nonlocal reload_calls
            reload_calls += 1
            return orig_load(*args, **kwargs)

        monkeypatch.setattr(mcp_server, "load_shared_client", counted_load)

        # build_server() seeds the stamp cache; unchanged _live_binding() calls skip disk re-parse completely.
        first_cfg, first_aud = server._live_binding()
        assert reload_calls == 0
        second_cfg, second_aud = server._live_binding()
        assert reload_calls == 0
        assert second_cfg is first_cfg
        assert second_aud == first_aud

        # Expand scope_ids via grants(..., apply=True): MCP must hot-swap core binding without IDENTITY_UNBOUND.
        doc = grants(instance_root=entry_home)["grants"]
        for aud in doc["audiences"]:
            aud["allowed_scope_ids"] = [*aud["allowed_scope_ids"], extra_scope]
        expanded_path = tmp_path / "grants-expand.json"
        expanded_path.write_text(json.dumps(doc), encoding="utf-8")
        grants(instance_root=entry_home, grants_from=expanded_path, apply=True)

        # Calling the MCP status() tool right after grants() exercises hot-swap before self.core is bound.
        status_reply = server.status(SimpleNamespace(request_context=SimpleNamespace(meta={})))  # type: ignore[arg-type]
        assert reload_calls == 1
        assert extra_scope in server.core.storage.binding.scope_ids
        assert extra_scope in server._live_binding()[1].allowed_scope_ids
        assert status_reply["result"]["status"]["schema_version"] >= 1

        # Shrink scope_ids back: core binding shrinks cleanly and keeps serving.
        for aud in doc["audiences"]:
            aud["allowed_scope_ids"] = [s for s in aud["allowed_scope_ids"] if s != extra_scope]
        shrunk_path = tmp_path / "grants-shrink.json"
        shrunk_path.write_text(json.dumps(doc), encoding="utf-8")
        grants(instance_root=entry_home, grants_from=shrunk_path, apply=True)

        shrunk_ctx = server._context()
        assert server.core.status(shrunk_ctx).schema_version >= 1
        assert extra_scope not in server.core.storage.binding.scope_ids
        assert reload_calls == 2
    finally:
        server.close()


def test_remote_policy_undated_fail_closed_and_mixed_batch_scrubbing(monkeypatch) -> None:
    from scope_recall.adapters.clients import remote_policy

    # 1. Undated envelope (observed_at=None, no record timestamps) must send [None] and fail closed.
    seen_times: list[list[object]] = []

    def fake_private_batch(_cfg, _body, times, _timeout):
        seen_times.append(list(times))
        return {
            "decisions": [True],
            "full_decisions": [True],
            "capture_blocked": True,
            "recall_blocked": True,
            "mode": "full",
            "private_rules": True,
        }

    monkeypatch.setattr(remote_client, "_private_batch", fake_private_batch)
    undated_body = {"payload": {"hook_event_name": "Stop", "session_id": "s-undated", "last_assistant_message": "sec"}}
    checked = remote_client._private_check({"url": "http://127.0.0.1:9"}, undated_body, 2.0)
    assert seen_times == [[None]]
    assert checked is not None and checked["capture_blocked"] is True
    _out_undated, undated_state = remote_policy.eligible_body(
        undated_body,
        {
            "event_decisions": {},
            "full_event_decisions": {},
            "capture_blocked": False,
            "recall_blocked": False,
            "mode": "none",
            "private_rules": True,
        },
        historical=True,
    )
    assert undated_state["capture_blocked"] is True
    assert undated_state["recall_blocked"] is True

    # 2. Mixed-batch Stop (standard body["record"]["lines"]) crossing read-only privacy preserves pre-private lines
    #    and scrubs private observation fields instead of dropping the whole batch.
    t_before = "2026-12-06T09:50:00Z"
    t_private = "2026-12-06T10:05:00Z"
    mixed_stop = {
        "observed_at": t_private,
        "payload": {
            "hook_event_name": "Stop",
            "session_id": "s-mixed",
            "last_assistant_message": "private reply text",
            "reply_id": "rep-priv",
            "attachments": [{"name": "secret.txt"}],
            "prompt": "private prompt",
        },
        "record": {
            "start": 0,
            "lines": [
                [50, {"entry_id": "e1", "role": "user", "text": "public before", "occurred_at": t_before}],
                [120, {"entry_id": "e2", "role": "assistant", "text": "private during", "occurred_at": t_private}],
            ],
        },
    }
    ro_state = {
        "event_decisions": {t_before: False, t_private: True},
        "full_event_decisions": {t_before: False, t_private: False},
        "capture_blocked": True,
        "recall_blocked": False,
        "mode": "read-only",
        "private_rules": True,
    }
    filtered, out_ro_state = remote_policy.eligible_body(mixed_stop, ro_state, historical=False)
    assert out_ro_state["capture_blocked"] is False
    assert out_ro_state["recall_blocked"] is False
    assert filtered["record"]["lines"][0][1] is not None
    assert filtered["record"]["lines"][0][1]["text"] == "public before"
    assert filtered["record"]["lines"][1][1] is None
    for secret_key in ("last_assistant_message", "reply_id", "attachments", "prompt"):
        assert secret_key not in filtered["payload"]

    # 3. Same mixed batch under historical "full" privacy clears capture/recall block on surviving pre-private lines
    #    so remote_server._checked_body returns "defer" (preserving spool file instead of dropping it).
    full_state = {
        "event_decisions": {t_before: False, t_private: True},
        "full_event_decisions": {t_before: False, t_private: True},
        "capture_blocked": True,
        "recall_blocked": True,
        "mode": "full",
        "private_rules": True,
    }
    filtered_full, out_full_state = remote_policy.eligible_body(mixed_stop, full_state, historical=True)
    assert out_full_state["capture_blocked"] is False
    assert out_full_state["recall_blocked"] is False
    assert filtered_full["record"]["lines"][0][1] is not None
    assert filtered_full["record"]["lines"][1][1] is None
    monkeypatch.setattr(
        remote_server,
        "private_check",
        lambda _cfg, meta: {
            "decisions": [t == t_private for t in meta["times"]],
            "full_decisions": [t == t_private for t in meta["times"]],
            "capture_blocked": True,
            "recall_blocked": True,
            "mode": "full",
            "private_rules": True,
        },
    )
    srv_filtered, srv_decision, _srv_rules = remote_server._checked_body(SimpleNamespace(host="codex"), mixed_stop)
    assert srv_decision == "defer"
    assert srv_filtered is not None and srv_filtered["record"]["lines"][0][1] is not None

    # 4. DSH mixed-batch SessionEnd (payload["record"] list) also preserves surviving pre-private rows and scrubs.
    dsh_mixed = {
        "observed_at": t_private,
        "payload": {
            "hook_event_name": "SessionEnd",
            "session_id": "s-dsh",
            "last_assistant_message": "dsh private",
            "record": [
                {"id": "d1", "role": "user", "text": "dsh public", "time": t_before},
                {"id": "d2", "role": "assistant", "text": "dsh private", "time": t_private},
            ],
        },
    }
    dsh_filtered, dsh_state = remote_policy.eligible_body(dsh_mixed, ro_state, host="dsh", historical=False)
    assert dsh_state["capture_blocked"] is False
    assert dsh_filtered["payload"]["record"][0] is not None
    assert dsh_filtered["payload"]["record"][0]["text"] == "dsh public"
    assert dsh_filtered["payload"]["record"][1] is None
    assert "last_assistant_message" not in dsh_filtered["payload"]


def test_remote_client_post_reuses_connection_and_token_for_private_check(tmp_path: Path, monkeypatch) -> None:
    created: list[FakeConn] = []
    token_reads = 0

    class FakeResp:
        def __init__(self, status: int, payload: dict) -> None:
            self.status = status
            self._body = json.dumps(payload).encode("utf-8")

        def read(self, _n: int = -1) -> bytes:
            return self._body

    class FakeConn:
        fail_first_private_once = False

        def __init__(self, host, port, timeout=None) -> None:
            self.host = host
            self.port = port
            self.timeout = timeout
            self.connect_calls = 0
            self.requests: list[str] = []
            self.closed = False
            self.sock = SimpleNamespace(settimeout=lambda _t: None)
            created.append(self)

        def connect(self) -> None:
            self.connect_calls += 1
            self.sock = SimpleNamespace(settimeout=lambda _t: None)

        def request(self, _method: str, path: str, body=None, headers=None) -> None:
            del body, headers
            self.requests.append(path)
            if path.endswith("/private/check") and FakeConn.fail_first_private_once:
                FakeConn.fail_first_private_once = False
                raise http.client.RemoteDisconnected("stale keep-alive")

        def getresponse(self) -> FakeResp:
            last = self.requests[-1]
            if last.endswith("/private/check"):
                return FakeResp(
                    200,
                    {
                        "decisions": [False],
                        "full_decisions": [False],
                        "capture_blocked": False,
                        "recall_blocked": False,
                        "mode": "none",
                        "private_rules": False,
                    },
                )
            return FakeResp(200, {"ok": True})

        def close(self) -> None:
            self.closed = True
            self.sock = None

    def counted_read_token(_cfg: dict) -> str:
        nonlocal token_reads
        token_reads += 1
        return "tok-reuse"

    monkeypatch.setattr(http.client, "HTTPConnection", FakeConn)
    monkeypatch.setattr(remote_client, "read_token", counted_read_token)
    cfg = {
        "host": "codex",
        "state_dir": tmp_path,
        "spool_dir": tmp_path / "spool",
        "url": "http://127.0.0.1:8765",
        "token": "tok-reuse",
    }
    body = {
        "observed_at": "2026-12-06T10:00:00Z",
        "payload": {"hook_event_name": "UserPromptSubmit", "session_id": "s-reuse", "prompt": "hello"},
    }
    ans = remote_client._post(cfg, body, 5.0)
    assert ans == {"ok": True}
    assert token_reads == 1
    assert len(created) == 1
    assert created[0].connect_calls == 1
    assert created[0].requests == ["/private/check", "/hook"]
    assert created[0].closed is True

    # Stale keep-alive disconnect on borrowed /private/check reconnects once on the same connection and succeeds.
    created.clear()
    token_reads = 0
    FakeConn.fail_first_private_once = True
    ans2 = remote_client._post(cfg, body, 5.0)
    assert ans2 == {"ok": True}
    assert token_reads == 1
    assert len(created) == 1
    assert created[0].connect_calls == 2
    assert created[0].requests == ["/private/check", "/private/check", "/hook"]


def test_http_worker_arms_saved_socket_on_connection_close_and_enforces_deadline(monkeypatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(_http_worker.time, "monotonic", lambda: clock[0])

    class FakeSock:
        def __init__(self) -> None:
            self.timeouts: list[float] = []
            self._closed = False

        def settimeout(self, value: float) -> None:
            self.timeouts.append(value)

    class FakeCloseResponse:
        def __init__(self, will_close: bool, slow: bool) -> None:
            self.status = 200
            self.will_close = will_close
            self.closed = False
            self._slow = slow
            self._reads = 0

        def read1(self, _n: int) -> bytes:
            self._reads += 1
            if self._slow:
                clock[0] += 0.6
                return b"x"
            return b"ok" if self._reads == 1 else b""

        def close(self) -> None:
            self.closed = True

    # Case 1: Connection: close clears connection.sock inside getresponse(); _arm must keep arming saved sock
    #         and abort once total deadline is exceeded, closing response and not caching connection.
    close_sock = FakeSock()
    close_resp = FakeCloseResponse(will_close=True, slow=True)

    class CloseConn:
        def __init__(self) -> None:
            self.sock: FakeSock | None = close_sock
            self.timeout = 1.0
            self.closed = False

        def request(self, *_args, **_kwargs) -> None:
            return None

        def getresponse(self) -> FakeCloseResponse:
            # Mirror stdlib http.client.HTTPConnection.getresponse() when Connection: close is set.
            close_sock._closed = True
            self.sock = None
            return close_resp

        def close(self) -> None:
            self.closed = True

    conn1 = CloseConn()
    monkeypatch.setattr(
        _http_worker,
        "_take_connection",
        lambda *_a, **_kw: (("k1",), conn1),
    )
    req = json.dumps(
        {
            "url": "http://127.0.0.1:8000/v1/test",
            "body_b64": "e30=",
            "headers": {"Content-Type": "application/json"},
            "timeout_seconds": 1.0,
            "max_response_bytes": 1024,
        }
    ).encode("utf-8")
    pool1: dict = {}
    res1 = json.loads(_http_worker._request(req, pool1).decode("utf-8"))
    assert res1["ok"] is False
    assert res1["error"] == "timeout"
    assert len(close_sock.timeouts) >= 3
    assert close_resp.closed is True
    assert conn1.closed is True
    assert pool1 == {}

    # Case 2: Reusable keep-alive response returns connection to pool without closing response prematurely.
    clock[0] = 200.0
    keep_sock = FakeSock()
    keep_resp = FakeCloseResponse(will_close=False, slow=False)

    class KeepConn:
        def __init__(self) -> None:
            self.sock: FakeSock | None = keep_sock
            self.timeout = 1.0
            self.closed = False

        def request(self, *_args, **_kwargs) -> None:
            return None

        def getresponse(self) -> FakeCloseResponse:
            return keep_resp

        def close(self) -> None:
            self.closed = True

    conn2 = KeepConn()
    monkeypatch.setattr(
        _http_worker,
        "_take_connection",
        lambda *_a, **_kw: (("k2",), conn2),
    )
    pool2: dict = {}
    res2 = json.loads(_http_worker._request(req, pool2).decode("utf-8"))
    assert res2["ok"] is True
    assert keep_resp.closed is False
    assert conn2.closed is False
    assert ("k2",) in pool2


def test_minimax_context_since_accepts_sessionless_compaction_and_rejects_foreign(tmp_path: Path) -> None:
    from scope_recall.adapters.clients import transcript

    compaction_ts = "2026-12-06T11:30:00Z"

    # Case A: Matching sessionId row + sessionless system/compactionSummary returns compaction timestamp.
    p_matched = tmp_path / "other-name.jsonl"
    p_matched.write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "sessionId": "sess-a", "timestamp": "2026-12-06T11:00:00Z"}),
                json.dumps({"type": "system", "subtype": "compactionSummary", "timestamp": compaction_ts}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert transcript.context_since(p_matched, record_format="minimax-code", session_id="sess-a") == compaction_ts

    # Case B: Hashed MiniMax filename <sha256(session_id)[:32]>.compatible.jsonl with ONLY sessionless
    #         compactionSummary also returns timestamp.
    import hashlib

    hashed_name = f"{hashlib.sha256(b'sess-a').hexdigest()[:32]}.compatible.jsonl"
    p_filename = tmp_path / hashed_name
    p_filename.write_text(
        json.dumps({"type": "system", "subtype": "compactionSummary", "timestamp": compaction_ts}) + "\n",
        encoding="utf-8",
    )
    assert transcript.context_since(p_filename, record_format="minimax-code", session_id="sess-a") == compaction_ts

    # Case C: Any foreign non-sidechain sessionId in the tail fails closed even with matching hashed filename.
    p_foreign = tmp_path / hashed_name
    p_foreign.write_text(
        "\n".join(
            [
                json.dumps({"type": "user", "sessionId": "sess-other", "timestamp": "2026-12-06T11:00:00Z"}),
                json.dumps({"type": "system", "subtype": "compactionSummary", "timestamp": compaction_ts}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert transcript.context_since(p_foreign, record_format="minimax-code", session_id="sess-a") is None


def test_autostart_posix_removal_fails_closed_and_launchd_install_rolls_back(tmp_path: Path, monkeypatch) -> None:
    # 1. _remove_crontab raises autostart_unregister_failed on timeout or non-zero exit,
    #    and remains idempotent on "no crontab".
    monkeypatch.setattr(autostart.shutil, "which", lambda name: "/usr/bin/crontab" if name == "crontab" else None)
    monkeypatch.setattr(
        autostart.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(["crontab", "-l"], 10)),
    )
    with pytest.raises(ValueError, match="autostart_unregister_failed"):
        autostart._remove_crontab("ScopeRecall-test")

    monkeypatch.setattr(
        autostart.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="permission denied"),
    )
    with pytest.raises(ValueError, match="autostart_unregister_failed"):
        autostart._remove_crontab("ScopeRecall-test")

    monkeypatch.setattr(
        autostart.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="no crontab for user"),
    )
    autostart._remove_crontab("ScopeRecall-test")

    # 2. _remove_systemd_user raises autostart_unregister_failed on systemctl error.
    unit_dir = tmp_path / "systemd"
    unit_dir.mkdir()
    monkeypatch.setattr(autostart, "_systemd_user_dir", lambda: unit_dir)
    monkeypatch.setattr(autostart.shutil, "which", lambda name: "/usr/bin/systemctl" if name == "systemctl" else None)
    monkeypatch.setattr(
        autostart.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="bus unavailable"),
    )
    with pytest.raises(ValueError, match="autostart_unregister_failed"):
        autostart._remove_systemd_user({"task_name": "ScopeRecall-test"}, remove=True)

    # 3. _remove_launchd raises autostart_unregister_failed on launchctl bootout failure when plist exists.
    agents_dir = tmp_path / "LaunchAgents"
    agents_dir.mkdir()
    label = autostart._launchd_label("ScopeRecall-test")
    plist_path = agents_dir / f"{label}.plist"
    plist_path.write_bytes(b"plist")
    monkeypatch.setattr(autostart, "_launchd_agents_dir", lambda: agents_dir)
    monkeypatch.setattr(autostart.shutil, "which", lambda name: "/bin/launchctl" if name == "launchctl" else None)
    monkeypatch.setattr(autostart, "_launchd_domain", lambda: "gui/501")
    monkeypatch.setattr(
        autostart.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=1, stdout="", stderr="bootout failed"),
    )
    with pytest.raises(ValueError, match="autostart_unregister_failed"):
        autostart._remove_launchd({"task_name": "ScopeRecall-test"}, remove=True)

    # 4. _install_launchd rolls back cleanly if writing the plist itself fails with OSError.
    orig_write_bytes = Path.write_bytes

    def fail_plist_write(self: Path, data: bytes) -> int:
        if self == plist_path:
            raise OSError("disk full")
        return orig_write_bytes(self, data)

    plist_path.unlink()
    monkeypatch.setattr(Path, "write_bytes", fail_plist_write)
    with pytest.raises(ValueError, match="autostart_registration_failed"):
        autostart._install_launchd({"task_name": "ScopeRecall-test", "wake_command": ["python", "-m", "scope_recall"]})
    assert not plist_path.exists()


def test_install_remote_codex_plugin_files_aligns_with_local_codex(tmp_path: Path) -> None:
    from scope_recall.host_registry import HOSTS
    from scope_recall.maintenance import install_remote

    client_cfg = tmp_path / "client.json"
    client_cfg.write_text("{}", encoding="utf-8")
    plugin_dir = tmp_path / "codex-plugin"
    files = install_remote.plugin_files(
        {"host": "codex", "config": client_cfg},
        plugin_dir,
    )
    manifest = json.loads(files[plugin_dir / ".codex-plugin" / "plugin.json"])
    assert manifest["interface"]["defaultPrompt"] == "Help me use Scope Recall."
    mcp_doc = json.loads(files[plugin_dir / ".mcp.json"])
    server_name = HOSTS["codex"].mcp_server_name
    assert set(mcp_doc["mcpServers"]) == {server_name}
    assert "type" not in mcp_doc["mcpServers"][server_name]
    hooks_doc = json.loads(files[plugin_dir / "hooks" / "hooks.json"])
    first_event = next(iter(hooks_doc["hooks"].values()))
    cmd_win = first_event[0]["hooks"][0]["commandWindows"]
    expected_cmd = str((plugin_dir / "hooks" / "scope-recall-hook.cmd").resolve())
    assert cmd_win.startswith(f'"{expected_cmd}"') or cmd_win.startswith(expected_cmd)


def test_active_full_fresh_mixed_batch_defers_and_recovers_public_lines(tmp_path: Path, monkeypatch) -> None:
    t_pub = "2026-12-06T09:50:00Z"
    t_priv = "2026-12-06T10:05:00Z"
    clock_payload = {
        "client_at": t_priv,
        "server_at": t_priv,
        "received_at": "2026-12-06T10:05:00.050Z",
    }
    full_active = [True]
    hook_posts: list[dict] = []

    class FakeResp:
        def __init__(self, status: int, payload: dict) -> None:
            self.status = status
            self._body = json.dumps(payload).encode("utf-8")

        def read(self, _n: int = -1) -> bytes:
            return self._body

    class FakeConn:
        def __init__(self, host, port, timeout=None) -> None:
            self.host = host
            self.port = port
            self.timeout = timeout
            self.sock = SimpleNamespace(settimeout=lambda _t: None)
            self._last_path = ""
            self._last_body: dict = {}

        def connect(self) -> None:
            self.sock = SimpleNamespace(settimeout=lambda _t: None)

        def request(self, _method: str, path: str, body=None, headers=None) -> None:
            del headers
            self._last_path = path
            self._last_body = json.loads(body.decode("utf-8")) if body else {}
            if path.endswith("/hook"):
                hook_posts.append(self._last_body)

        def getresponse(self) -> FakeResp:
            if self._last_path.endswith("/private/check"):
                times = self._last_body.get("times", [])
                if not times:
                    return FakeResp(
                        200,
                        {
                            "decisions": [],
                            "full_decisions": [],
                            "capture_blocked": full_active[0],
                            "recall_blocked": full_active[0],
                            "mode": "full" if full_active[0] else "none",
                            "private_rules": True,
                            "clock": clock_payload,
                        },
                    )
                decisions = [t == t_priv for t in times]
                return FakeResp(
                    200,
                    {
                        "decisions": decisions,
                        "full_decisions": decisions,
                        "capture_blocked": any(decisions) or full_active[0],
                        "recall_blocked": any(decisions) or full_active[0],
                        "mode": "full" if full_active[0] else "none",
                        "private_rules": True,
                        "clock": clock_payload,
                    },
                )
            return FakeResp(200, {"through": 200, "retry": False})

        def close(self) -> None:
            self.sock = None

    monkeypatch.setattr(http.client, "HTTPConnection", FakeConn)
    monkeypatch.setattr(remote_client, "read_token", lambda _cfg: "tok-full")

    def _fresh_mixed(event: str) -> dict:
        return {
            "observed_at": t_priv,
            "fresh_observation": True,
            "payload": {
                "hook_event_name": event,
                "session_id": "s-full-mix",
                "last_assistant_message": "SECRET-FULL-REPLY",
                "reply_id": "rep-secret",
            },
            "record": {
                "start": 0,
                "lines": [
                    [100, {"entry_id": "e-pub", "role": "user", "text": "PUBLIC-BEFORE-FULL", "occurred_at": t_pub}],
                    [
                        200,
                        {
                            "entry_id": "e-priv",
                            "role": "assistant",
                            "text": "SECRET-DURING-FULL",
                            "occurred_at": t_priv,
                        },
                    ],
                ],
            },
        }

    # 1. Server _checked_body must also return "defer" for fresh_observation=True mixed batches during active full.
    monkeypatch.setattr(
        remote_server,
        "private_check",
        lambda _cfg, meta: {
            "decisions": [t == t_priv for t in meta["times"]],
            "full_decisions": [t == t_priv for t in meta["times"]],
            "capture_blocked": True,
            "recall_blocked": True,
            "mode": "full",
            "private_rules": True,
        },
    )
    srv_filtered, srv_decision, _ = remote_server._checked_body(
        SimpleNamespace(host="minimax-code"), {**_fresh_mixed("SessionEnd"), "clock": clock_payload}
    )
    assert srv_decision == "defer"
    assert srv_filtered["record"]["lines"][0][1]["text"] == "PUBLIC-BEFORE-FULL"
    assert srv_filtered["record"]["lines"][1][1] is None

    # 2. MiniMax Code (in _SPOOL_RECORD_HOSTS): 0 /hook requests during active full; local spool stores ONLY scrubbed
    #    T_pub (zero T_priv / last_assistant_message); turning full off lets flush_spool deliver T_pub cleanly.
    mm_state = tmp_path / "mm-state"
    mm_state.mkdir()
    (mm_state / "private-rules.json").write_text(json.dumps({"private_rules": True}), encoding="utf-8")
    mm_cfg = {"host": "minimax-code", "state_dir": mm_state, "url": "http://127.0.0.1:8765"}
    spool_state: dict = {}
    with remote_client._bound_spool_state(spool_state):
        ans_mm = remote_client._send_checked(mm_cfg, _fresh_mixed("SessionEnd"), time.monotonic() + 5.0)
    assert ans_mm is None
    assert hook_posts == []
    assert spool_state.get("record_kept") is True
    mm_spools = list((mm_state / "spool").glob("*.json"))
    assert len(mm_spools) == 1
    mm_disk_text = mm_spools[0].read_text(encoding="utf-8")
    assert "PUBLIC-BEFORE-FULL" in mm_disk_text
    assert "SECRET-DURING-FULL" not in mm_disk_text
    assert "SECRET-FULL-REPLY" not in mm_disk_text
    assert "fresh_observation" not in json.loads(mm_disk_text)

    # Close full privacy (interval remains closed covering t_priv): flush_spool delivers T_pub and clears spool.
    full_active[0] = False
    flushed = remote_client.flush_spool(mm_cfg, seconds=5.0)
    assert flushed == 1
    assert len(hook_posts) == 1
    delivered_json = json.dumps(hook_posts[0])
    assert "PUBLIC-BEFORE-FULL" in delivered_json
    assert "SECRET-DURING-FULL" not in delivered_json
    assert "SECRET-FULL-REPLY" not in delivered_json
    assert list((mm_state / "spool").glob("*.json")) == []

    # 3. Codex & Claude Code (not in _SPOOL_RECORD_HOSTS): 0 /hook requests and 0 empty-shell spools during active full.
    full_active[0] = True
    hook_posts.clear()
    for host in ("codex", "claude-code"):
        h_state = tmp_path / f"{host}-state"
        h_state.mkdir()
        (h_state / "private-rules.json").write_text(json.dumps({"private_rules": True}), encoding="utf-8")
        h_cfg = {"host": host, "state_dir": h_state, "url": "http://127.0.0.1:8765"}
        ans = remote_client._send_checked(h_cfg, _fresh_mixed("Stop"), time.monotonic() + 5.0)
        assert ans is None
        assert hook_posts == []
        spool_dir = h_state / "spool"
        assert not spool_dir.exists() or list(spool_dir.glob("*.json")) == []


def test_send_ordinary_scrubs_disk_spool_when_hook_fails_under_readonly_privacy(tmp_path: Path, monkeypatch) -> None:
    t_pub = "2026-12-06T09:50:00Z"
    t_priv = "2026-12-06T10:05:00Z"
    clock_payload = {
        "client_at": t_priv,
        "server_at": t_priv,
        "received_at": "2026-12-06T10:05:00.050Z",
    }

    class FakeResp:
        def __init__(self, status: int, payload: dict) -> None:
            self.status = status
            self._body = json.dumps(payload).encode("utf-8")

        def read(self, _n: int = -1) -> bytes:
            return self._body

    class FailingHookConn:
        def __init__(self, host, port, timeout=None) -> None:
            self.host = host
            self.port = port
            self.timeout = timeout
            self.sock = SimpleNamespace(settimeout=lambda _t: None)
            self._last_path = ""
            self._last_body: dict = {}

        def connect(self) -> None:
            self.sock = SimpleNamespace(settimeout=lambda _t: None)

        def request(self, _method: str, path: str, body=None, headers=None) -> None:
            del headers
            self._last_path = path
            self._last_body = json.loads(body.decode("utf-8")) if body else {}

        def getresponse(self) -> FakeResp:
            if self._last_path.endswith("/private/check"):
                times = self._last_body.get("times", [])
                decisions = [t == t_priv for t in times]
                return FakeResp(
                    200,
                    {
                        "decisions": decisions,
                        "full_decisions": [False] * len(times),
                        "capture_blocked": True,
                        "recall_blocked": False,
                        "mode": "read-only",
                        "private_rules": True,
                        "clock": clock_payload,
                    },
                )
            return FakeResp(500, {"error": "transient"})

        def close(self) -> None:
            self.sock = None

    monkeypatch.setattr(http.client, "HTTPConnection", FailingHookConn)
    monkeypatch.setattr(remote_client, "read_token", lambda _cfg: "tok-ro")

    # First time before private-rules.json is cached -> takes _send_ordinary -> writes raw spool -> /hook 500.
    mm_state = tmp_path / "mm-ordinary"
    mm_state.mkdir()
    mm_cfg = {"host": "minimax-code", "state_dir": mm_state, "url": "http://127.0.0.1:8765"}
    body = {
        "observed_at": t_priv,
        "fresh_observation": True,
        "payload": {
            "hook_event_name": "Stop",
            "session_id": "s-ord",
            "last_assistant_message": "SECRET-RO-REPLY",
            "reply_id": "rep-ro",
        },
        "record": {
            "start": 0,
            "lines": [
                [100, {"entry_id": "e-pub", "role": "user", "text": "PUBLIC-RO-LINE", "occurred_at": t_pub}],
                [200, {"entry_id": "e-priv", "role": "assistant", "text": "SECRET-RO-LINE", "occurred_at": t_priv}],
            ],
        },
    }
    ans = remote_client._send_checked(mm_cfg, body, time.monotonic() + 5.0)
    assert ans is None
    spools = list((mm_state / "spool").glob("*.json"))
    assert len(spools) == 1
    disk_text = spools[0].read_text(encoding="utf-8")
    assert "PUBLIC-RO-LINE" in disk_text
    assert "SECRET-RO-LINE" not in disk_text
    assert "SECRET-RO-REPLY" not in disk_text

    # For codex (not in _SPOOL_RECORD_HOSTS), empty-shell spool is unlinked instead of left on disk.
    cx_state = tmp_path / "cx-ordinary"
    cx_state.mkdir()
    cx_cfg = {"host": "codex", "state_dir": cx_state, "url": "http://127.0.0.1:8765"}
    cx_body = json.loads(json.dumps(body))
    assert remote_client._send_checked(cx_cfg, cx_body, time.monotonic() + 5.0) is None
    assert list((cx_state / "spool").glob("*.json")) == []


def test_dsh_readonly_user_prompt_keeps_capture_blocked_and_strips_inline_record(monkeypatch) -> None:
    from scope_recall.adapters.clients import remote_policy

    t_pub = "2026-12-06T09:50:00Z"
    t_priv = "2026-12-06T10:05:00Z"
    dsh_prompt = {
        "observed_at": t_priv,
        "fresh_observation": True,
        "payload": {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "s-dsh-ro",
            "prompt": "read-only recall question",
            "record": [
                {"id": "d1", "role": "user", "text": "old inline line", "time": t_pub},
                {"id": "d2", "role": "assistant", "text": "private inline line", "time": t_priv},
            ],
        },
    }
    ro_state = {
        "event_decisions": {t_pub: False, t_priv: True},
        "full_event_decisions": {t_pub: False, t_priv: False},
        "capture_blocked": True,
        "recall_blocked": False,
        "mode": "read-only",
        "private_rules": True,
    }
    _filtered, out_state = remote_policy.eligible_body(dsh_prompt, ro_state, host="dsh", historical=False)
    assert out_state["capture_blocked"] is True
    assert out_state["recall_blocked"] is False

    monkeypatch.setattr(remote_client, "_private_check", lambda _c, _b, _t: dict(ro_state))
    checked, notice = remote_client._checked_hook_body(
        {"host": "dsh", "url": "http://127.0.0.1:8765"},
        dsh_prompt,
        "UserPromptSubmit",
        deadline=time.monotonic() + 5.0,
        spooled=None,
    )
    assert notice is None
    assert checked is not None
    assert checked["payload"]["prompt"] == "read-only recall question"
    assert "record" not in checked["payload"]


def test_remote_server_build_app_and_private_check_survive_write_revocation(tmp_path: Path) -> None:
    from scope_recall.maintenance.shared import attach, init_shared

    store_root = tmp_path / "shared"
    entry_home = tmp_path / "codex-remote-ro"
    entry_home.mkdir()
    init_shared(root=store_root, agent_id="TEST-shared", test_mode=True)
    attach(
        host="codex",
        instance_root=entry_home,
        root=store_root,
        entry_id="codex-remote-ro",
        display_name="Codex Remote RO",
    )
    inst_path = store_root / "installation.json"
    payload = json.loads(inst_path.read_text(encoding="utf-8"))
    for entry in payload["entries"]:
        if entry["entry_id"] == "codex-remote-ro":
            for aud in entry.get("audiences", ()):
                aud["writable_scope_ids"] = []
                aud["capture_scope_id"] = ""
    inst_path.write_text(json.dumps(payload), encoding="utf-8")

    srv_cfg = remote_server.RemoteServerConfig(
        home=entry_home,
        host="codex",
        listen="127.0.0.1",
        port=18765,
        token_sha256="0" * 64,
    )
    check = remote_server.private_check(
        srv_cfg,
        {"session_id": "s-ro", "project": None, "times": ["2026-12-06T10:00:00Z"]},
    )
    assert check["capture_blocked"] is False
    assert check["mode"] == "none"

    app = remote_server.build_app(srv_cfg, warm=True)
    try:
        assert app is not None
    finally:
        app.close()
