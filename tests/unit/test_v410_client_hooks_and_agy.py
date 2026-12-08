"""Unit regression tests for Track D: anti-override, /rerank, conversation window, cron context, and AGY bounds."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import io
import json
import sqlite3
import sys
import threading
import time
import types
from dataclasses import replace
from functools import partial
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from scope_recall.adapters.clients import antigravity, local_endpoint, remote_server, transcript
from scope_recall.adapters.clients.hermes_resident import HermesResidentHandler
from scope_recall.adapters.clients.hook_answer import HookDiagnostics
from scope_recall.adapters.clients.prompt_recall import (
    PromptRecall,
    extract_conversation_window,
    populate_recall_context_options,
    scrub_conversation_turn,
    sync_gatekeeper_diagnostics,
)
from scope_recall.adapters.hermes import ScopeRecallHermesAdapter
from scope_recall.adapters.hermes.installation import build_installation_manifest, install_hermes_scope_recall
from scope_recall.adapters.shared_entries import (
    attach_shared_entry,
    attach_shared_record,
    client_entry_record,
    new_shared_payload,
    read_shared_payload,
    write_shared_payload,
)
from scope_recall.contracts import TrustedContext

from tests.unit.test_antigravity_record import step
from tests.v11_support import recall_packet, source_event

NOW = "2026-11-27T10:00:00Z"


class _KeepOpenBytesIO(io.BytesIO):
    """Retain written bytes after BaseHTTPRequestHandler closes its wfile wrapper."""

    def close(self) -> None:
        return None


class _FakeSocket:
    """In-memory stream adapter backing BaseHTTPRequestHandler and HTTPResponse without real sockets."""

    def __init__(self, incoming: bytes) -> None:
        self._incoming = io.BytesIO(incoming)
        self.outgoing = _KeepOpenBytesIO()

    def makefile(self, mode: str, *_args, **_kwargs):
        return self._incoming if "r" in mode else self.outgoing

    def sendall(self, data: bytes) -> None:
        self.outgoing.write(data)

    def settimeout(self, _timeout: float | None) -> None:
        return None

    def setsockopt(self, *_args, **_kwargs) -> None:
        return None

    def close(self) -> None:
        return None


def _dispatch_handler(
    endpoint: local_endpoint.HookEndpoint,
    method: str,
    path: str,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    hdrs = {"Host": "127.0.0.1", "Content-Length": str(len(body)), **(headers or {})}
    head = "".join(f"{name}: {value}\r\n" for name, value in hdrs.items())
    raw_request = f"{method} {path} HTTP/1.1\r\n{head}\r\n".encode("ascii") + body
    sock = _FakeSocket(raw_request)
    local_endpoint._Handler(sock, ("127.0.0.1", 0), SimpleNamespace(endpoint=endpoint))
    response = http.client.HTTPResponse(_FakeSocket(sock.outgoing.getvalue()))
    response.begin()
    return response.status, {key.lower(): value for key, value in response.getheaders()}, response.read()


def _make_stub_hook(*, has_vectors: bool = True, attach_calls: list[object] | None = None):
    hook = SimpleNamespace(
        core=SimpleNamespace(private_mode=lambda _ctx: None),
        diagnostics=HookDiagnostics(),
        has_vectors=has_vectors,
        resident_outcome=None,
        _deferred_attach_audience="synthetic-audience",
        session_of=lambda _payload: "TEST-session",
        remaining=lambda deadline: max(0.0, deadline - time.monotonic()),
        clock=SimpleNamespace(monotonic=time.monotonic),
        note=lambda reason, gaps=(): setattr(hook.diagnostics, "last_reason", reason),
        ensure_runtime=lambda audience, deadline=None: (
            attach_calls.append(audience) if attach_calls is not None else None
        ),
        resident_recall=None,
    )
    return hook


def _setup_shared_client_entry(
    tmp_path: Path, *, host: str = "claude-code", entry_id: str = "ag-1"
) -> tuple[Path, Path]:
    store_root = tmp_path / "store"
    write_shared_payload(store_root, new_shared_payload(store_root, agent_id="TEST-agent", test_mode=True))
    seed_home = tmp_path / "seed"
    seed_home.mkdir()
    attach_shared_entry(
        store_root,
        build_installation_manifest(
            seed_home, agent_id="TEST-agent", user_id="TEST-owner", agent_workspace="ws", test_mode=True
        ),
        entry_id="seed",
        display_name="Seed",
        now=NOW,
    )
    scope = next(
        row for row in read_shared_payload(store_root)["entries"][0]["audiences"] if row["kind"] == "owner_private"
    )
    client_home = tmp_path / entry_id
    attach_shared_record(
        store_root,
        client_entry_record(
            host=host,
            home=client_home,
            entry_id=entry_id,
            display_name="Test Client",
            attached_at=NOW,
            allowed_scope_ids=scope["allowed_scope_ids"],
            writable_scope_ids=scope["writable_scope_ids"],
            capture_scope_id=scope["capture_scope_id"],
        ),
        now=NOW,
    )
    return store_root, client_home


def test_prompt_recall_gate_decided_empty_blocks_immediate_fallback(monkeypatch):
    """_accept_server honors gate_decided_empty=True even when resident reports no vector channel."""
    own_calls: list[int] = []
    attach_calls: list[object] = []
    for fields in (
        {"gate_decided_empty": True, "gatekeeper_backend": "local_onnx", "recall_vectors": True},
        {
            "gate_decided_empty": True,
            "gatekeeper_backend": "cloud_rerank",
            "recall_vectors": False,
            "recall_vector_gap": "vector_unavailable",
        },
    ):
        own_calls.clear()
        attach_calls.clear()
        hook = _make_stub_hook(has_vectors=True, attach_calls=attach_calls)
        hook.resident_recall = lambda *_a, fields=fields: ({}, dict(fields))
        prompt = PromptRecall(hook)
        monkeypatch.setattr(
            prompt, "own", lambda *a, **k: own_calls.append(1) or PromptRecall._notice("TEST-must-not-override")
        )
        out = prompt.answer({}, SimpleNamespace(compaction_seq=None), "query", "req-1", (), time.monotonic() + 4.0, ())
        assert out == {}
        assert own_calls == []
        assert attach_calls == []
        assert hook.diagnostics.gate_decided_empty is True
        assert hook.diagnostics.gatekeeper_backend == fields["gatekeeper_backend"]


def test_prompt_recall_gate_decided_empty_blocks_slow_fallback_and_preserves_control(monkeypatch):
    """_choose_after_fallback refuses local override on gate_decided_empty=True while normal faults still fall back."""
    monkeypatch.setattr("scope_recall.adapters.clients.prompt_recall._LOCAL_RECALL_RESERVE_S", 5.0)
    monkeypatch.setattr("scope_recall.adapters.clients.prompt_recall._RESIDENT_MIN_S", 0.2)
    hook = _make_stub_hook(has_vectors=True)
    own_started = threading.Event()

    def slow_resident(*_args):
        own_started.wait(timeout=1.0)
        time.sleep(0.05)
        return {}, {"gate_decided_empty": True, "gatekeeper_backend": "consolidation_llm", "recall_vectors": True}

    def fast_own(*_args, **_kwargs):
        own_started.set()
        hook.diagnostics.recall_vectors = True
        return PromptRecall._notice("TEST-local-ungated-noise")

    hook.resident_recall = slow_resident
    prompt = PromptRecall(hook)
    monkeypatch.setattr(prompt, "own", fast_own)
    chosen = prompt.answer({}, SimpleNamespace(compaction_seq=None), "query", "req-2", (), time.monotonic() + 3.0, ())
    assert chosen == {}
    assert hook.diagnostics.gate_decided_empty is True
    assert hook.diagnostics.gatekeeper_backend == "consolidation_llm"

    control_hook = _make_stub_hook(has_vectors=True)
    control_hook.resident_recall = lambda *_a: (
        PromptRecall._notice("TEST-server-lexical"),
        {"gate_decided_empty": False, "recall_vectors": False, "recall_vector_gap": "vector_unavailable"},
    )
    control_prompt = PromptRecall(control_hook)

    def local_with_vectors(*_a, **_k):
        control_hook.diagnostics.recall_vectors = True
        return PromptRecall._notice("TEST-own-vectors")

    monkeypatch.setattr(control_prompt, "own", local_with_vectors)
    out = control_prompt.answer(
        {}, SimpleNamespace(compaction_seq=None), "query", "req-3", (), time.monotonic() + 4.0, ()
    )
    assert out == PromptRecall._notice("TEST-own-vectors")
    assert control_hook.diagnostics.gate_decided_empty is False


@pytest.mark.parametrize("control", [{"gate_decided_empty": True}, {"gaps": ["gate_decided_empty"]}])
def test_empty_packet_control_overrides_false_trace(control):
    diagnostics = HookDiagnostics()
    sync_gatekeeper_diagnostics(diagnostics, {"items": [], **control}, {"gate_decided_empty": False})
    assert diagnostics.gate_decided_empty is True
    sync_gatekeeper_diagnostics(diagnostics, {"items": [{}], **control}, {"gate_decided_empty": True})
    assert diagnostics.gate_decided_empty is False


def test_prompt_recall_own_syncs_gatekeeper_and_forwards_window(tmp_path: Path, monkeypatch):
    """PromptRecall.own propagates gatekeeper flags and passes scrubbed SQLite prior turns without mutating context."""
    from scope_recall.core.vector_failure import _TRACE

    home = tmp_path / "hermes-own-window"
    binding, core = install_hermes_scope_recall(home, agent_id="TEST-agent")
    ctx = TrustedContext(binding, "S-own-1", binding.scope_ids, "human_direct", recent_messages=("CURRENT_PROMPT",))
    scope_id = next(iter(binding.scope_ids))
    core.record_event(
        ctx,
        source_event(content="<scope-recall>only injected text</scope-recall>", source_event_key="k-empty"),
        scope_id=scope_id,
    )
    core.record_event(
        ctx,
        source_event(content="<scope-recall>stale block</scope-recall>\nReal earlier ask", source_event_key="k-real"),
        scope_id=scope_id,
    )
    cur = core.record_event(
        ctx, source_event(content="CURRENT_PROMPT", source_event_key="k-cur"), scope_id=scope_id
    ).event_refs[0]
    captured: list[dict[str, object]] = []

    def spy_recall(
        context,
        _req,
        *,
        conversation_window=("SENTINEL",),
        actor_context="UNSET",
        trace_payload=None,
        gaps=None,
        **_kw,
    ):
        captured.append(
            {
                "recent_messages": context.recent_messages,
                "conversation_window": conversation_window,
                "actor_context": actor_context,
            }
        )
        if trace_payload and (active := _TRACE.get()) is not None:
            active.update(trace_payload)
        return recall_packet(status="no_match", items=[], gaps=gaps or [])

    monkeypatch.setattr(core, "prepare_recall_render", lambda _c, _p: SimpleNamespace(canonical_text="", context=None))
    hook = SimpleNamespace(
        core=core,
        config=SimpleNamespace(entry_id="e1", entry_name="Entry 1"),
        host="claude-code",
        remote_paths=False,
        call=SimpleNamespace(local_record=False),
        diagnostics=HookDiagnostics(),
        _deferred_attach_audience=None,
        _host_working_dir=None,
        _project_root=None,
        remaining=lambda deadline: max(0.0, deadline - time.monotonic()),
        clock=SimpleNamespace(monotonic=time.monotonic, utc_now=lambda: NOW),
        note=lambda reason, gaps=(): setattr(hook.diagnostics, "last_reason", reason),
    )
    monkeypatch.setattr(
        core,
        "recall_packet",
        partial(spy_recall, trace_payload={"gate_decided_empty": True, "gatekeeper_backend": "local_onnx"}),
    )
    res1 = PromptRecall(hook).own(
        ctx, "CURRENT_PROMPT", "req-t1", (f"{cur.ref}@{cur.revision}",), time.monotonic() + 2.0, ()
    )
    assert res1 == {}
    assert hook.diagnostics.gate_decided_empty is True
    assert hook.diagnostics.gatekeeper_backend == "local_onnx"
    assert captured == [
        {
            "recent_messages": ("CURRENT_PROMPT",),
            "conversation_window": ("Real earlier ask",),
            "actor_context": "primary",
        }
    ]
    monkeypatch.setattr(
        core,
        "recall_packet",
        partial(spy_recall, gaps=["gate_decided_empty", "gatekeeper_backend:cloud_rerank"]),
    )
    hook.diagnostics = HookDiagnostics()
    res2 = PromptRecall(hook).own(
        ctx, "CURRENT_PROMPT", "req-t2", (f"{cur.ref}@{cur.revision}",), time.monotonic() + 2.0, ()
    )
    assert res2 == {}
    assert hook.diagnostics.gate_decided_empty is True
    assert hook.diagnostics.gatekeeper_backend == "cloud_rerank"


def test_local_endpoint_rerank_route_errors(tmp_path: Path, monkeypatch):
    """Check endpoint authorization and structured failures for unavailable inference."""
    os_home = tmp_path / "os-home"
    os_home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(os_home))
    monkeypatch.setenv("HOME", str(os_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: os_home))

    _store_root, client_home = _setup_shared_client_entry(tmp_path)
    endpoint = local_endpoint.HookEndpoint(client_home, "claude-code", resident=True, library=True)
    endpoint.port = 45678
    endpoint._advertise()
    assert json.loads(endpoint.path.read_text(encoding="utf-8"))["rerank"] is False

    local_reranker = import_module("scope_recall.runtime.local_reranker")
    with monkeypatch.context() as ready_patch:
        ready_patch.setattr(local_reranker, "local_reranker_status", lambda _dir: "ready")
        endpoint._advertise()
        assert json.loads(endpoint.path.read_text(encoding="utf-8"))["rerank"] is True

    valid_body = json.dumps({"query": "DMIT IP", "documents": ["doc a", "doc b"], "remaining": 1.5}).encode("utf-8")
    auth_header = {"Authorization": f"Bearer {endpoint.token}"}

    st_401, _, body_401 = _dispatch_handler(endpoint, "POST", "/rerank", valid_body, {"Authorization": "Bearer wrong"})
    assert st_401 == 401 and json.loads(body_401)["error"] == "unauthorized"

    bad_body = json.dumps({"query": "x", "documents": ["a"], "remaining": 0}).encode("utf-8")
    st_400, _, body_400 = _dispatch_handler(endpoint, "POST", "/rerank", bad_body, auth_header)
    assert st_400 == 400 and json.loads(body_400)["error"] == "invalid_request"

    def missing_optional_dependency(name):
        raise ImportError(name)

    with monkeypatch.context() as patch:
        patch.setattr(local_reranker, "import_module", missing_optional_dependency)
        status, _, body = _dispatch_handler(endpoint, "POST", "/rerank", valid_body, auth_header)
        assert status == 503 and json.loads(body)["error"] == "local_reranker_deps_missing"
        patch.setattr(local_reranker, "import_module", lambda _name: object())
        patch.setattr(local_reranker, "is_model_ready", lambda _path: False)
        status, _, body = _dispatch_handler(endpoint, "POST", "/rerank", valid_body, auth_header)
        assert status == 503 and json.loads(body)["error"] == "local_reranker_model_not_ready"

    monkeypatch.setitem(sys.modules, "scope_recall.runtime.local_reranker", None)
    st_503, _, body_503 = _dispatch_handler(endpoint, "POST", "/rerank", valid_body, auth_header)
    assert st_503 == 503 and json.loads(body_503)["error"] == "local_reranker_unavailable"

    seen_payloads: list[dict] = []
    fake_reranker = types.ModuleType("scope_recall.runtime.local_reranker")
    fake_reranker.handle_rerank_payload = lambda req: (  # type: ignore[attr-defined]
        seen_payloads.append(req) or {"scores": [0.91, 0.12], "model": "hs-rerank-1"}
    )
    monkeypatch.setitem(sys.modules, "scope_recall.runtime.local_reranker", fake_reranker)

    st_200, _, body_200 = _dispatch_handler(endpoint, "POST", "/rerank", valid_body, auth_header)
    assert st_200 == 200 and json.loads(body_200) == {"scores": [0.91, 0.12], "model": "hs-rerank-1"}
    assert seen_payloads == [{"query": "DMIT IP", "documents": ["doc a", "doc b"], "remaining": 1.5}]

    fake_reranker.handle_rerank_payload = (  # type: ignore[attr-defined]
        lambda _req: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    st_err, _, body_err = _dispatch_handler(endpoint, "POST", "/rerank", valid_body, auth_header)
    assert st_err == 503 and json.loads(body_err)["error"] == "rerank_failed"


def test_remote_server_surfaces_gatekeeper_diagnostics_without_override(tmp_path: Path, monkeypatch):
    """remote_server propagates gate_decided_empty and gatekeeper_backend from kept resident without override."""
    _store_root, home = _setup_shared_client_entry(tmp_path, host="claude-code", entry_id="remote-cc-1")
    token_sha = hashlib.sha256(b"test-token").hexdigest()
    remote_server.write_server_config(home, "claude-code", listen="127.0.0.1", port=18888, token_sha256=token_sha)
    cfg = remote_server.load_server_config(home, "claude-code")

    monkeypatch.setattr(PromptRecall, "own", lambda *_a, **_k: PromptRecall._notice("TEST-must-not-override-remote"))
    answer = remote_server.handle_request(
        cfg,
        {
            "payload": {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "TEST-remote-gate",
                "prompt_id": "p-1",
                "turn_id": "t-1",
                "prompt": "What happened yesterday?",
                "cwd": str(home),
            },
            "observed_at": NOW,
        },
        recaller=lambda *_a, **_k: (
            {},
            {"gate_decided_empty": True, "gatekeeper_backend": "local_onnx", "recall_vectors": True},
        ),
    )
    assert answer["result"] == {}
    assert answer["gate_decided_empty"] is True
    assert answer["gatekeeper_backend"] == "local_onnx"


def _seed_conversation_events(
    target_a: HermesResidentHandler, target_b: HermesResidentHandler
) -> tuple[TrustedContext, str]:
    ctx_a = TrustedContext(
        target_a.target.to_binding(),
        "entry-a:S1",
        target_a.target.scope_ids,
        "human_direct",
        entry_id="entry-a",
        recent_messages=("CURRENT_TASK_RAW",),
    )
    ctx_a_other = TrustedContext(
        target_a.target.to_binding(), "entry-a:S2", target_a.target.scope_ids, "human_direct", entry_id="entry-a"
    )
    ctx_b = TrustedContext(
        target_b.target.to_binding(), "entry-a:S1", target_b.target.scope_ids, "human_direct", entry_id="entry-b"
    )
    scope_id = next(iter(target_a.target.scope_ids))
    records = [
        (target_a, ctx_a, "human_direct", "user", "Turn 0 oldest visible", "k0", "2026-11-27T09:50:00Z"),
        (
            target_a,
            ctx_a,
            "human_direct",
            "user",
            "<scope-recall>injected block one</scope-recall>\nUser turn one " + ("x" * 260),
            "k1",
            "2026-11-27T09:51:00Z",
        ),
        (
            target_a,
            ctx_a,
            "assistant_visible",
            "assistant",
            "Recalled memory (compact; inspect references for full content):\n"
            "fact (current; human_direct) | DMIT old | 2026-10-01 | ev@1\n\nAssistant reply one",
            "k2",
            "2026-11-27T09:52:00Z",
        ),
        (target_a, ctx_a, "tool_observation", "tool", "HIDDEN TOOL OUTPUT", "k-tool", "2026-11-27T09:53:00Z"),
        (target_a, ctx_a_other, "human_direct", "user", "OTHER SESSION MESSAGE", "k-os", "2026-11-27T09:54:00Z"),
        (target_b, ctx_b, "human_direct", "user", "OTHER ENTRY MESSAGE", "k-oe", "2026-11-27T09:55:00Z"),
    ]
    for handler, ctx, origin, role, content, key, stamp in records:
        handler.core.record_event(
            replace(ctx, actor_origin=origin),
            source_event(
                origin=origin, role=role, content=content, source_event_key=key, occurred_at=stamp, recorded_at=stamp
            ),
            scope_id=scope_id,
        )
    cur = target_a.core.record_event(
        ctx_a,
        source_event(
            content="CURRENT_TASK_RAW",
            source_event_key="k-cur",
            occurred_at="2026-11-27T09:56:00Z",
            recorded_at="2026-11-27T09:56:00Z",
        ),
        scope_id=scope_id,
    ).event_refs[0]
    return ctx_a, f"{cur.ref}@{cur.revision}"


def test_conversation_window_scrubs_isolates_and_preserves_recent_messages(tmp_path: Path):
    """Window extraction returns 1-2 scrubbed visible prior turns without touching TrustedContext.recent_messages."""
    store_root = tmp_path / "TEST-shared-store"
    write_shared_payload(store_root, new_shared_payload(store_root, agent_id="TEST-agent", test_mode=True))
    homes: dict[str, Path] = {}
    for eid in ("entry-a", "entry-b"):
        home = tmp_path / eid
        home.mkdir()
        manifest = build_installation_manifest(
            home, agent_id="TEST-agent", user_id="TEST-owner", agent_workspace="default", test_mode=True
        )
        attach_shared_entry(store_root, manifest, entry_id=eid, display_name=eid, now=NOW)
        homes[eid] = home

    target_a = HermesResidentHandler.from_home(homes["entry-a"])
    target_b = HermesResidentHandler.from_home(homes["entry-b"])
    try:
        ctx_a, cur_ref = _seed_conversation_events(target_a, target_b)
        window = extract_conversation_window(
            target_a.core, ctx_a, current_refs=(cur_ref,), current_prompt="CURRENT_TASK_RAW"
        )
        assert len(window) == 2
        assert window[0].startswith("User turn one ") and len(window[0]) == 240
        assert window[1] == "Assistant reply one"
        joined = " ".join(window)
        forbidden_tokens = (
            "injected block",
            "Recalled memory",
            "HIDDEN TOOL",
            "OTHER SESSION",
            "OTHER ENTRY",
            "CURRENT_TASK_RAW",
        )
        for forbidden in forbidden_tokens:
            assert forbidden not in joined
        assert ctx_a.recent_messages == ("CURRENT_TASK_RAW",)
        assert scrub_conversation_turn("why is Recalled memory working?") == "why is Recalled memory working?"
    finally:
        target_a.close()
        target_b.close()


@pytest.mark.parametrize("agent_context", ["primary", "subagent", "cron", "flush"])
def test_hermes_resident_propagates_actor_context_and_window(tmp_path: Path, monkeypatch, agent_context: str):
    """HermesResidentHandler passes actor_context and window while preserving TrustedContext.recent_messages[-1]."""
    home = tmp_path / f"hermes-{agent_context}"
    install_hermes_scope_recall(home, agent_id="TEST-agent")
    resident = HermesResidentHandler.from_home(home)
    recorded: list[dict] = []
    try:
        ctx = TrustedContext(resident.target.to_binding(), "TEST-cron-sess", resident.target.scope_ids, "human_direct")
        scope_id = next(iter(resident.target.scope_ids))
        resident.core.record_event(
            ctx,
            source_event(content="<scope-recall>old</scope-recall>\nPrior heartbeat message", source_event_key="kp1"),
            scope_id=scope_id,
        )
        cur = resident.core.record_event(
            ctx, source_event(content="CURRENT_CRON_PROMPT", source_event_key="kc1"), scope_id=scope_id
        ).event_refs[0]

        def fake_recall(context, _request, *, conversation_window=("SENTINEL",), actor_context="UNSET", **_kwargs):
            recorded.append(
                {
                    "recent_messages": context.recent_messages,
                    "conversation_window": conversation_window,
                    "actor_context": actor_context,
                }
            )
            return recall_packet(
                status="no_match", items=[], gaps=["gate_decided_empty", "gatekeeper_backend:local_onnx"]
            )

        monkeypatch.setattr(resident.core, "recall_packet", fake_recall)
        monkeypatch.setattr(
            resident.core,
            "prepare_recall_render",
            lambda _c, _p: SimpleNamespace(render_ref="r1", canonical_text="", context={}),
        )
        resident.resident_recall_for(
            {
                "scope": {
                    "platform": "cli",
                    "user_id": "local",
                    "chat_type": "cli",
                    "chat_id": "local",
                    "thread_id": "main",
                    "agent_identity": "TEST-agent",
                    "agent_workspace": "default",
                    "agent_context": agent_context,
                    "gateway_session_key": "",
                },
                "session_id": "TEST-cron-sess",
                "recent_messages": ["CURRENT_CRON_PROMPT"],
                "request": {
                    "protocol_version": "1.1",
                    "request_id": "req-hermes-1",
                    "query": "CURRENT_CRON_PROMPT",
                    "mode": "auto",
                    "max_items": 6,
                    "budget_tokens": 4096,
                },
                "prepare_render": True,
            },
            (f"{cur.ref}@{cur.revision}",),
            (),
            3.0,
        )
        assert recorded == [
            {
                "recent_messages": ("CURRENT_CRON_PROMPT",),
                "conversation_window": ("Prior heartbeat message",),
                "actor_context": agent_context,
            }
        ]
        assert resident.diagnostics.gate_decided_empty is True
        assert resident.diagnostics.gatekeeper_backend == "local_onnx"
    finally:
        resident.close()


@pytest.mark.parametrize("agent_context", ["primary", "subagent", "cron", "flush"])
def test_hermes_prefetch_local_fallback_propagates_actor_context(tmp_path: Path, monkeypatch, agent_context: str):
    """Prefetch._local_recall forwards actor_context and prior window while leaving recent_messages[-1] intact."""
    home = tmp_path / f"hermes-pf-{agent_context}"
    binding, seed_core = install_hermes_scope_recall(home, agent_id="TEST-agent")
    seed_ctx = TrustedContext(binding, "TEST-prefetch-sess", binding.scope_ids, "human_direct")
    seed_core.record_event(
        seed_ctx,
        source_event(content="Recalled memory: stale\n\nEarlier task turn", source_event_key="k-pf-prior"),
        scope_id=next(iter(binding.scope_ids)),
    )
    provider = ScopeRecallHermesAdapter()
    recorded: list[dict] = []
    provider.initialize(
        "TEST-prefetch-sess",
        hermes_home=str(home),
        agent_identity="TEST-agent",
        agent_workspace="default",
        platform="cli",
        agent_context=agent_context,
    )
    try:
        provider.on_turn_start(2, "CURRENT_PREFETCH_TASK", session_id="TEST-prefetch-sess", turn_id="t1")

        def fake_prefetch(context, _request, *, conversation_window=("SENTINEL",), actor_context="UNSET", **_kwargs):
            recorded.append(
                {
                    "recent_messages": context.recent_messages,
                    "conversation_window": conversation_window,
                    "actor_context": actor_context,
                }
            )
            return recall_packet(status="no_match", items=[])

        monkeypatch.setattr(provider._require_core(), "recall_packet", fake_prefetch)
        provider.prefetch("CURRENT_PREFETCH_TASK", session_id="TEST-prefetch-sess")
        assert recorded == [
            {
                "recent_messages": ("CURRENT_PREFETCH_TASK",),
                "conversation_window": ("Earlier task turn",),
                "actor_context": agent_context,
            }
        ]
    finally:
        provider.shutdown()


def test_antigravity_bounded_tail_read_and_step_dedup_over_4mib(tmp_path: Path, monkeypatch):
    """Over 4 MiB transcript_full.jsonl hits tail window under 1 MiB, keeps step dedup and 2 MiB context_since."""
    session = str(uuid4())
    path = tmp_path / session / ".system_generated" / "logs" / "transcript_full.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    heavy_blob = "B" * 300_000
    real_open = Path.open
    with real_open(path, "w", encoding="utf-8") as stream:
        for idx in range(16):
            row = step(idx, type="GENERIC", source="MODEL", content=heavy_blob, created_at="2026-11-27T08:00:00Z")
            stream.write(json.dumps(row) + "\n")
    assert path.stat().st_size > 4 * 1024 * 1024

    bytes_read_calls: list[int] = []

    def tracked_open(self: Path, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        if self == path and args and "rb" in args[0]:
            real_read = handle.read

            def measured_read(n=-1):
                chunk = real_read(n)
                bytes_read_calls.append(len(chunk))
                return chunk

            handle.read = measured_read  # type: ignore[method-assign]
        return handle

    monkeypatch.setattr(Path, "open", tracked_open)

    step_idx, prompt_text = 16, "Repeat question at tail"
    user_envelope = f"<USER_REQUEST>\n{prompt_text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>meta"
    with real_open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(step(step_idx, content=user_envelope, created_at="2026-11-27T09:00:00Z")) + "\n")
    bytes_read_calls.clear()
    payload = {
        "conversationId": session,
        "workspacePaths": [str(tmp_path)],
        "transcriptPath": str(path),
        "lastUserInput": prompt_text,
        "invocationNum": 0,
        "initialNumSteps": step_idx + 1,
    }
    first = antigravity.normalize(payload, "PreInvocation")
    assert first["turn_id"] == f"step:{step_idx}" and "scope_recall_in_context_since" not in first
    assert bytes_read_calls[0] <= 128 * 1024 + 1
    assert bytes_read_calls[1] <= transcript._ANTIGRAVITY_CONTEXT_TAIL_BYTES

    with real_open(path, "a", encoding="utf-8") as stream:
        reply_row = step(
            step_idx + 1, type="PLANNER_RESPONSE", source="MODEL", content="Reply A", created_at="2026-11-27T09:01:00Z"
        )
        ckpt_row = step(step_idx + 2, type="CHECKPOINT", source="SYSTEM", created_at="2026-11-27T09:01:30Z")
        stream.write(json.dumps(reply_row) + "\n" + json.dumps(ckpt_row) + "\n")
        for offset in (3, 4):
            pad_row = step(
                step_idx + offset,
                type="GENERIC",
                source="MODEL",
                content="C" * 280_000,
                created_at="2026-11-27T09:02:00Z",
            )
            stream.write(json.dumps(pad_row) + "\n")
    bytes_read_calls.clear()
    assert antigravity.normalize({**payload, "initialNumSteps": step_idx + 5}, "PreInvocation") == {}
    assert 0 < max(bytes_read_calls) <= antigravity._AGY_PROMPT_SNAPSHOT_MAX_BYTES + 1

    next_step = step_idx + 5
    with real_open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(step(next_step, content=user_envelope, created_at="2026-11-27T09:03:00Z")) + "\n")
    second = antigravity.normalize({**payload, "initialNumSteps": next_step + 1}, "PreInvocation")
    assert second["turn_id"] == f"step:{next_step}"
    assert second["scope_recall_in_context_since"] == "2026-11-27T09:01:30Z"

    cursor = transcript.Cursor(tmp_path / "entry-home", session, path).load()
    page = transcript.read(path, cursor, rows=transcript.antigravity_said)
    roles_texts = [(entry.entry_id, entry.role, entry.text) for _off, entry in page if entry is not None]
    assert (f"step:{step_idx}", "user", prompt_text) in roles_texts
    assert (f"step:{step_idx + 1}", "assistant", "Reply A") in roles_texts
    assert (f"step:{next_step}", "user", prompt_text) in roles_texts


def _seed_remote_alpha_claim(tmp_path: Path, token_sha: str):
    """Create a remote entry, seed a verified alpha claim, and return (home, remote_cfg, audience, core, claim)."""
    from scope_recall.adapters.clients.config import load_remote_client
    from scope_recall.adapters.clients.identity import resolve_runtime_audience, trusted_context
    from scope_recall.core import CoreConfig, MemoryCore

    from tests.contract.test_claims import draft

    _store_root, home = _setup_shared_client_entry(tmp_path, host="claude-code", entry_id="remote-cc-p15")
    remote_server.write_server_config(home, "claude-code", listen="127.0.0.1", port=18890, token_sha256=token_sha)
    remote_cfg = load_remote_client(home, "claude-code")
    audience = resolve_runtime_audience(remote_cfg, None)
    default_ctx = trusted_context(remote_cfg, audience, session_id="S-default", project_root="C:/TEST/repo-alpha")
    assert default_ctx.project_identity == "unverified"
    core = MemoryCore(CoreConfig(remote_cfg.to_binding()))
    trusted_alpha = trusted_context(
        remote_cfg,
        audience,
        session_id="S-seed-alpha",
        mutation=True,
        project_root="C:/TEST/repo-alpha",
        project_identity="remote",
    )
    src = core.record_event(
        trusted_alpha,
        source_event(content="Alpha deployment uses blue-green DNS.", source_event_key="alpha-seed"),
        scope_id=audience.capture_scope_id,
    ).event_refs[0]
    src_obj = core.source(trusted_alpha, src.ref, src.revision)
    assert src_obj is not None
    claim = core.records.accept_claim_proposals(
        trusted_alpha,
        {
            "protocol_version": "1.1",
            "source_refs": [f"{src.ref}@{src.revision}"],
            "claim_proposals": [draft(src_obj, value="blue-green DNS")],
            "resume_proposals": [],
            "reference_proposals": [],
        },
        scope_id=audience.capture_scope_id,
        remaining_seconds=10,
    ).items[0]
    return home, remote_cfg, audience, core, claim


def test_remote_unmapped_cwd_stays_unverified_and_cannot_claim_other_project(tmp_path: Path):
    """Unmapped remote cwds stay unverified and cannot claim sibling project records."""
    from scope_recall.adapters.clients.handler import CodexHookHandler
    from scope_recall.core.background_context import claim_project_filter, claim_project_matches
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance

    token_sha = hashlib.sha256(b"p15-token").hexdigest()
    home, remote_cfg, audience, core, claim = _seed_remote_alpha_claim(tmp_path, token_sha)
    unbound_cfg = remote_server.load_server_config(home, "claude-code")

    def matches_verified_root(tx, context: TrustedContext) -> bool:
        where, params = claim_project_filter(context, revision=claim.revision, allow_same_root=True)
        cursor = tx._check().execute(f"SELECT 1 FROM claims c WHERE c.claim_id=? AND {where}", (claim.ref, *params))
        return cursor.fetchone() is not None

    # Unbound remote server config marks self-reported cwd as unverified and blocks unpinned project claims.
    hook = CodexHookHandler.from_home(str(home), "claude-code", remote_paths=True)
    try:
        hook.bind_project_root({"cwd": "C:/TEST/repo-alpha"}, audience)
        unbound_reader = hook.context(audience, "S-spoof", "human_direct")
        assert unbound_reader.project_identity == "unverified"
        with core.storage.read(unbound_reader) as tx:
            assert not claim_project_matches(tx, unbound_reader, claim.ref, claim.revision)
            assert not matches_verified_root(tx, unbound_reader)
    finally:
        hook.close()

    # Enabling a project-scoped privacy rule fails closed on unbound remote cwds via handle_request & private_check.
    owner = MemoryManagement(
        core,
        InstallationMaintenance(
            TrustedContext(remote_cfg.to_binding(), "S-owner", audience.allowed_scope_ids, "host_generated")
        ),
    )
    owner.private_on(target="project", project="C:/TEST/repo-alpha", mode="read-only")
    checked = remote_server.private_check(
        unbound_cfg, {"session_id": "S-spoof", "project": "C:/TEST/repo-beta", "times": [NOW]}
    )
    assert checked["capture_blocked"] is True and checked["recall_blocked"] is True
    refused = remote_server.handle_request(
        unbound_cfg,
        {
            "payload": {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "S-spoof",
                "prompt_id": "p-spoof",
                "turn_id": "t-spoof",
                "prompt": "What happened in repo alpha?",
                "cwd": "C:/TEST/repo-alpha",
            },
            "observed_at": NOW,
        },
    )
    assert refused["reason"] == "private_mode"

    # Binding project_roots allows verified remote cwds under C:/TEST/repo-alpha while rejecting sibling cwds.
    remote_server.write_server_config(
        home,
        "claude-code",
        listen="127.0.0.1",
        port=18890,
        token_sha256=token_sha,
        project_roots=("C:/TEST/repo-alpha",),
    )
    bound_cfg = remote_server.load_server_config(home, "claude-code")
    hook_bound = CodexHookHandler.from_home(str(home), "claude-code", remote_paths=True)
    try:
        hook_bound.bind_project_root({"cwd": "C:/TEST/repo-alpha"}, audience)
        verified_ctx = hook_bound.context(audience, "S-other-alpha", "human_direct")
        assert verified_ctx.project_identity == "remote"
        assert verified_ctx.project_id is None
        with core.storage.read(verified_ctx) as tx:
            assert not claim_project_matches(tx, verified_ctx, claim.ref, claim.revision)
            assert matches_verified_root(tx, verified_ctx)

        hook_bound.bind_project_root({"cwd": "C:/TEST/repo-alpha/sub"}, audience)
        assert hook_bound.context(audience, "S-sub-alpha", "human_direct").project_identity == "remote"

        hook_bound.bind_project_root({"cwd": "C:/TEST/repo-alpha-fake"}, audience)
        fake_ctx = hook_bound.context(audience, "S-fake-sibling", "human_direct")
        assert fake_ctx.project_identity == "unverified"
        with core.storage.read(fake_ctx) as tx:
            assert not claim_project_matches(tx, fake_ctx, claim.ref, claim.revision)
            assert not matches_verified_root(tx, fake_ctx)
    finally:
        hook_bound.close()
    gamma = remote_server.private_check(
        bound_cfg, {"session_id": "S-other", "project": "C:/TEST/repo-gamma", "times": [NOW]}
    )
    alpha_sub = remote_server.private_check(
        bound_cfg, {"session_id": "S-other", "project": "C:/TEST/repo-alpha/sub", "times": [NOW]}
    )
    assert gamma["recall_blocked"] is True and alpha_sub["recall_blocked"] is False


def test_remote_project_revocation_and_unknown_cwd_are_live(tmp_path: Path):
    from scope_recall.adapters.clients.handler import CodexHookHandler
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance

    token_digest = "0" * 64
    home, client, audience, core, _claim = _seed_remote_alpha_claim(tmp_path, token_digest)
    root = "C:/TEST/repo-alpha"
    metadata = {"session_id": "S-project", "project": root, "times": [NOW]}
    owner_ctx = TrustedContext(client.to_binding(), "S-owner", audience.allowed_scope_ids, "host_generated")
    MemoryManagement(core, InstallationMaintenance(owner_ctx)).private_on(
        target="project", project=root, mode="read-only"
    )
    options = dict(listen="127.0.0.1", port=18890, token_sha256=token_digest)
    path = remote_server.write_server_config(home, client.host, project_roots=[root], **options)
    config = remote_server.load_server_config(home, client.host)
    assert remote_server.private_check(config, metadata)["mode"] == "read-only"
    for cwd in (None, "", "relative", {"path": root}):
        assert remote_server.private_check(config, {**metadata, "project": cwd})["mode"] == "full"
    denied = remote_server.handle_request(
        config,
        {
            "payload": {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "S-project",
                "prompt_id": "turn-without-cwd",
                "prompt": "Keep this prompt private",
            },
            "observed_at": NOW,
        },
    )
    assert denied["reason"] == "private_mode"

    raw = json.loads(path.read_text(encoding="utf-8"))
    for malformed in ({root: True}, root, [root, 1], [root, "relative"], None):
        path.write_text(json.dumps({**raw, "project_roots": malformed}), encoding="utf-8")
        assert remote_server.private_check(config, metadata)["mode"] == "full"
        with pytest.raises(remote_server.RemoteServerError, match="project_roots"):
            remote_server.load_server_config(home, client.host)
    remote_server.write_server_config(home, client.host, **options)
    assert remote_server.private_check(config, metadata)["mode"] == "full"
    hook = CodexHookHandler.from_home(str(home), client.host, remote_paths=True)
    try:
        hook.bind_project_root({}, audience)
        unknown = hook.context(audience, "S-project", "human_direct")
        assert unknown.project_root is None and unknown.project_identity == "unverified"
        assert core.private_mode(unknown) == "full"
        assert core.private_mode(replace(unknown, project_identity="local")) is None
    finally:
        hook.close()


def test_kept_remote_recaller_reads_revoked_project_roots(tmp_path: Path, monkeypatch):
    from scope_recall.adapters.clients.handler import CodexHookHandler

    _, home = _setup_shared_client_entry(tmp_path)
    host = "claude-code"
    root = "c:/test/alpha"
    options = dict(listen="127.0.0.1", port=18890, token_sha256="0" * 64)
    remote_server.write_server_config(home, host, project_roots=[root], **options)
    config = remote_server.load_server_config(home, host)
    kept = remote_server._kept_recaller(config)

    def inspect_project(handler, payload, _refs, _gaps, _remaining):
        handler.bind_project_root(payload, handler.audience_of(payload))
        return {"identity": handler._project_identity}

    monkeypatch.setattr(CodexHookHandler, "resident_recall_for", inspect_project)
    monkeypatch.setattr(CodexHookHandler, "runtime_ready", property(lambda _handler: True))
    payload = {"cwd": root, "session_id": "S-project"}
    try:
        assert kept(payload, (), (), 2)[0] == {"identity": "remote"}
        remote_server.write_server_config(home, host, **options)
        assert kept(payload, (), (), 2)[0] == {"identity": "unverified"}
    finally:
        kept.close()


def test_remote_configure_preserves_roots_unless_explicitly_cleared(tmp_path: Path, capsys):
    from scope_recall.maintenance.doctor import _check_remote_entry
    from scope_recall.maintenance.doctor_report import DoctorReport

    _, home = _setup_shared_client_entry(tmp_path)
    command = [
        "configure",
        "--home",
        str(home),
        "--host",
        "claude-code",
        "--listen",
        "127.0.0.1",
        "--port",
        "18890",
        "--token-sha256",
        "0" * 64,
    ]
    root = "c:/test/alpha"
    assert remote_server.main([*command, "--project-root", root]) == 0
    assert remote_server.main(command) == 0
    config = remote_server.load_server_config(home, "claude-code")
    assert config.project_roots == (root,)
    assert remote_server.main([*command, "--clear-project-roots"]) == 0
    assert remote_server.load_server_config(home, "claude-code").project_roots == ()
    report = DoctorReport(host="claude-code", status="ok")
    _check_remote_entry(report, remote_server.config_path(home))
    assert report.status == "ok"
    assert report.checks[0]["result"] == "unconfigured"
    assert "--project-root" in report.checks[0]["detail"]
    capsys.readouterr()


def test_conversation_window_enforces_safety_blocks_private_and_future_time(tmp_path: Path, monkeypatch):
    """extract_conversation_window enforces safety, object_blocks, private intervals, and future cutoffs."""
    from scope_recall.adapters.clients.prompt_recall import _accepted_recall_context_kwargs
    from scope_recall.core import CoreConfig, MemoryCore, lineage
    from scope_recall.core.management import MemoryManagement
    from scope_recall.core.restore import InstallationMaintenance

    home = tmp_path / "hermes-p18"
    binding, core = install_hermes_scope_recall(home, agent_id="TEST-agent")
    scope_id = next(iter(binding.scope_ids))
    ctx = TrustedContext(
        binding,
        "S-p18",
        binding.scope_ids,
        "human_direct",
        project_root="C:/TEST/p18",
        recent_messages=("CURRENT_TURN",),
    )

    def _rec(content: str, key: str, occurred_at: str):
        return core.record_event(
            ctx,
            source_event(content=content, source_event_key=key, occurred_at=occurred_at, recorded_at=occurred_at),
            scope_id=scope_id,
        ).event_refs[0]

    first = _rec("Allowed oldest visible turn", "k-ok-1", "2026-11-27T09:50:00Z")
    quarantined_ref = _rec("Quarantined turn secret", "k-safety", "2026-11-27T09:51:00Z")
    blocked_ref = _rec("Object blocked turn", "k-objblock", "2026-11-27T09:52:00Z")
    second = _rec("Allowed second visible turn", "k-ok-2", "2026-11-27T09:53:00Z")
    dependent = _rec("Derived from held evidence", "k-dependent", "2026-11-27T09:53:59Z")
    cur_ref = _rec("Current turn prompt", "k-cur", "2026-11-27T09:54:00Z")
    for index in range(33):
        _rec(f"Future timestamp turn {index}", f"k-future-{index}", "2026-11-27T09:54:00.000001Z")

    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        conn.execute(
            "INSERT OR REPLACE INTO source_safety"
            "(source_ref, source_revision, state, rules_json, scanned_at) VALUES(?,?,?,?,?)",
            (quarantined_ref.ref, quarantined_ref.revision, "pending_review", '["review"]', NOW),
        )
        lineage.link(conn, "event", dependent.ref, dependent.revision, quarantined_ref.ref, quarantined_ref.revision)
        conn.execute(
            """INSERT INTO deletion_operations(
                operation_id, request_sha256, mode, scope_ids_json, requested_refs_json,
                expected_revisions_json, created_at, memory_epoch, layers_json, active_content_removed
            ) VALUES('op-p18', ?, 'suppress', '[]', '[]', '{}', ?, 1, '[]', 0)""",
            ("a" * 64, NOW),
        )
        conn.execute(
            "INSERT INTO object_blocks(object_kind, object_ref, scope_id, read_blocked, suppressed, operation_id) "
            "VALUES('event', ?, ?, 1, 0, 'op-p18')",
            (blocked_ref.ref, scope_id),
        )

    window = extract_conversation_window(
        core,
        ctx,
        current_refs=(f"{cur_ref.ref}@{cur_ref.revision}",),
        current_prompt="Current turn prompt",
        current_occurred_at="invalid-explicit",
    )
    assert window == ("Allowed oldest visible turn", "Allowed second visible turn")
    assert extract_conversation_window(core, ctx, current_refs=("event-pending@1",)) == ()
    assert extract_conversation_window(core, ctx, current_occurred_at="invalid-explicit") == ()
    assert ctx.recent_messages == ("CURRENT_TURN",)

    owner = MemoryManagement(core, InstallationMaintenance(ctx))
    owner.private_on(target="session", session="S-p18", mode="full")
    assert extract_conversation_window(core, ctx, current_occurred_at="2026-11-27T09:54:00Z") == ()
    owner.private_off(target="session", session="S-p18")

    real_core = MemoryCore(CoreConfig(binding))
    assert _accepted_recall_context_kwargs(real_core.recall_packet) == {
        "conversation_window",
        "conversation_window_refs",
        "actor_context",
    }
    assert not _accepted_recall_context_kwargs(lambda ctx_a, req_a, *, current_source_refs=(): None)
    seen_real_opts: list[dict[str, object]] = []
    real_recall_packet = real_core.recall_packet

    def spy_recall_packet(c_ctx, c_req, **c_opts):
        seen_real_opts.append(dict(c_opts))
        return real_recall_packet(c_ctx, c_req, **c_opts)

    monkeypatch.setattr(real_core, "recall_packet", spy_recall_packet)
    real_opts: dict[str, object] = {}
    populate_recall_context_options(
        real_core,
        ctx,
        real_opts,
        current_refs=(f"{cur_ref.ref}@{cur_ref.revision}",),
        current_prompt="Current turn prompt",
        budget_seconds=2.0,
        actor_context="primary",
    )
    assert real_opts["conversation_window"] == ("Allowed oldest visible turn", "Allowed second visible turn")
    assert real_opts["conversation_window_refs"] == (f"{first.ref}@1", f"{second.ref}@1")
    assert real_opts["actor_context"] == "primary"
    req_real = {
        "protocol_version": "1.1",
        "request_id": "req-p18-real",
        "query": "Current turn prompt",
        "mode": "auto",
        "max_items": 6,
        "budget_tokens": 4096,
    }
    packet = real_core.recall_packet(ctx, req_real, **real_opts)
    assert seen_real_opts and seen_real_opts[0]["conversation_window"] == (
        "Allowed oldest visible turn",
        "Allowed second visible turn",
    )
    assert packet.get("status") in {"ok", "no_match", "partial", "unavailable"}


def test_window_source_entering_private_mode_blocks_gatekeeper_send(tmp_path: Path):
    from scope_recall.core import private

    from tests.contract.test_claims import capture
    from tests.unit.test_v410_unified_pipeline import RecordingGatekeeper, _store
    from tests.v11_support import recall_request

    sent = []
    folder = tmp_path / "private-project"
    folder.mkdir()

    def send(request, _remaining):
        assert request.conversation_window == ("Private discussion about a different subject.",)
        private.open_interval(core.storage, core.clock, context, target="project", project=str(folder))
        private.require_outbound()
        sent.append(request)
        pytest.fail("private window reached the provider")

    gatekeeper = RecordingGatekeeper(send)
    core, context = _store(tmp_path, gatekeeper=gatekeeper)
    private_turn = capture(
        core, replace(context, project_root=str(folder)), "Private discussion about a different subject."
    )
    capture(core, replace(context, session_id="TEST-public-session"), "Orchard deployment uses the azure gateway.")
    options = {}
    populate_recall_context_options(
        core, context, options, budget_seconds=2, current_occurred_at="2026-09-01T12:01:00Z"
    )
    assert options["conversation_window_refs"] == (f"{private_turn.ref}@{private_turn.revision}",)
    packet = core.recall_packet(context, recall_request(query="Orchard deployment", mode="current"), **options)
    assert len(gatekeeper.calls) == 1 and sent == []
    assert packet["items"] == [] and "gatekeeper_evidence_withheld" in packet["gaps"]


@pytest.mark.parametrize("resident", [False, True])
def test_hook_window_uses_observed_time_before_capture_is_visible(tmp_path: Path, monkeypatch, resident: bool):
    from scope_recall.adapters.clients.handler import CodexHookHandler

    _, home = _setup_shared_client_entry(tmp_path)
    observed_at = "2026-11-27T09:54:00Z"
    hook = CodexHookHandler.from_home(
        str(home), "claude-code", event_clock=remote_server._ObservedClock(observed_at), remote_paths=True
    )
    kept = CodexHookHandler.from_home(str(home), "claude-code", remote_paths=True)
    payload = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "S-window",
        "prompt_id": "turn-current",
        "prompt": "Current uncaptured turn",
        "occurred_at": "invalid-explicit",
    }
    options = {}

    def recall(_ctx, _request, **kwargs):
        options.update(kwargs)
        return recall_packet(status="no_match", items=[])

    def ask(body, refs, gaps, remaining):
        answer = kept.resident_recall_for(body, refs, gaps, remaining)
        return answer, vars(kept.diagnostics)

    try:
        audience = hook.audience_of(payload)
        hook.bind_project_root(payload, audience)
        context = hook.context(audience, "S-window", "human_direct")
        for words, stamp in (("An earlier turn", "2026-11-27T09:53:00Z"), ("A later turn", "2026-11-27T09:55:00Z")):
            hook.core.record_event(
                context,
                source_event(source_event_key=words, content=words, occurred_at=stamp, recorded_at=stamp),
                scope_id=audience.capture_scope_id,
            )
        for handler in (hook, kept):
            monkeypatch.setattr(handler, "ensure_runtime", lambda *_a, **_kw: None)
            monkeypatch.setattr(handler.core, "recall_packet", recall)
        monkeypatch.setattr(hook, "capture", lambda *_a, **_kw: (("event-pending@1",), ()))
        hook.resident_outcome = "late"
        if resident:
            ask.in_process = True
            hook.resident_recall = ask
        hook.handle_payload(payload, local_record=False)
        assert hook.resident_outcome is None
        assert options["conversation_window"] == ("An earlier turn",)
        assert len(options["conversation_window_refs"]) == 1
    finally:
        kept.close()
        hook.close()


def test_prompt_recall_taken_keeps_gate_decided_empty_when_recall_incomplete(monkeypatch):
    """_taken accepts gate_decided_empty=True even when last_reason='recall_incomplete', across both answer paths."""
    incomplete_empty = {
        "gate_decided_empty": True,
        "gatekeeper_backend": "local_onnx",
        "last_reason": "recall_incomplete",
        "recall_vector_gap": "vector_unavailable",
        "recall_error_detail": "deadline_exceeded_release_fence",
        "recall_vectors": False,
    }
    for in_process in (False, True):
        own_calls: list[int] = []
        hook = _make_stub_hook(has_vectors=True)

        def resident_call(*_args, fields=incomplete_empty):
            return {}, dict(fields)

        if in_process:
            resident_call.in_process = True  # type: ignore[attr-defined]
        hook.resident_recall = resident_call
        prompt = PromptRecall(hook)
        monkeypatch.setattr(
            prompt,
            "own",
            lambda *a, _calls=own_calls, **k: _calls.append(1) or PromptRecall._notice("TEST-must-not-fallback"),
        )
        out = prompt.answer(
            {}, SimpleNamespace(compaction_seq=None), "query", "req-inc", (), time.monotonic() + 3.0, ()
        )
        assert out == {}
        assert own_calls == []
        assert hook.resident_outcome is None
        assert hook.diagnostics.gate_decided_empty is True
        assert hook.diagnostics.gatekeeper_backend == "local_onnx"


def test_hook_endpoint_rerank_advertisement_requires_resident_and_ready_model(tmp_path: Path, monkeypatch):
    """Verify P1-10 gating and lightweight readiness caching during _advertise heartbeats."""
    os_home = tmp_path / "os-home-p10"
    os_home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(os_home))
    monkeypatch.setenv("HOME", str(os_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: os_home))

    _store_root, client_home = _setup_shared_client_entry(tmp_path)
    mcp_ep = local_endpoint.HookEndpoint(client_home, "claude-code", resident=False, library=True)
    mcp_ep.port = 45679
    local_reranker = import_module("scope_recall.runtime.local_reranker")
    status_calls = 0

    def counted_status(_dir: Path) -> str:
        nonlocal status_calls
        status_calls += 1
        return "ready"

    with monkeypatch.context() as ready_patch:
        ready_patch.setattr(local_reranker, "local_reranker_status", counted_status)
        mcp_ep._advertise()
        assert json.loads(mcp_ep.path.read_text(encoding="utf-8"))["rerank"] is False
        assert status_calls == 0

        res_ep = local_endpoint.HookEndpoint(client_home, "claude-code", resident=True, library=True)
        res_ep.port = 45680
        res_ep._advertise()
        assert json.loads(res_ep.path.read_text(encoding="utf-8"))["rerank"] is True
        res_ep._advertise()
        assert status_calls == 1

    monkeypatch.setitem(sys.modules, "scope_recall.runtime.local_reranker", None)
    assert res_ep._rerank_ready() is False


def test_hook_endpoint_rerank_prebody_auth_size_timeout_proof_and_slots(tmp_path: Path, monkeypatch):
    """Verify P1-11 pre-read auth/length check, bounded socket timeout, signed proof, and BoundedSemaphore(4)."""
    os_home = tmp_path / "os-home-p11"
    os_home.mkdir()
    monkeypatch.setenv("USERPROFILE", str(os_home))
    monkeypatch.setenv("HOME", str(os_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: os_home))

    _store_root, client_home = _setup_shared_client_entry(tmp_path)
    res_ep = local_endpoint.HookEndpoint(client_home, "claude-code", resident=True, library=True)
    res_ep.port = 45680

    class SpyIncoming(io.BytesIO):
        def __init__(self, initial: bytes) -> None:
            super().__init__(initial)
            self.body_reads: list[int] = []

        def read1(self, size: int = -1) -> bytes:
            self.body_reads.append(size)
            return super().read(size)

    class SpySocket:
        def __init__(self, incoming: bytes) -> None:
            self.incoming_stream = SpyIncoming(incoming)
            self.outgoing = _KeepOpenBytesIO()
            self.timeouts: list[float | None] = []

        def makefile(self, mode: str, *_args, **_kwargs):
            return self.incoming_stream if "r" in mode else self.outgoing

        def sendall(self, data: bytes) -> None:
            self.outgoing.write(data)

        def settimeout(self, timeout: float | None) -> None:
            self.timeouts.append(timeout)

        def setsockopt(self, *_args, **_kwargs) -> None:
            return None

        def close(self) -> None:
            return None

    def dispatch_spy(body: bytes, headers: dict[str, str], declared_length: int | None = None):
        hdrs = {
            "Host": "127.0.0.1",
            "Content-Length": str(len(body) if declared_length is None else declared_length),
            **headers,
        }
        head = "".join(f"{name}: {value}\r\n" for name, value in hdrs.items())
        sock = SpySocket(f"POST /rerank HTTP/1.1\r\n{head}\r\n".encode("ascii") + body)
        local_endpoint._Handler(sock, ("127.0.0.1", 0), SimpleNamespace(endpoint=res_ep))
        resp = http.client.HTTPResponse(_FakeSocket(sock.outgoing.getvalue()))
        resp.begin()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, resp.read(), sock

    valid_body = json.dumps({"query": "q", "documents": ["a"], "remaining": 1.0}).encode("utf-8")
    st, _, _, sock_unauth = dispatch_spy(valid_body, {})
    assert st == 401 and sock_unauth.incoming_stream.body_reads == []

    st_big, _, raw_big, sock_big = dispatch_spy(
        b"", {"Authorization": f"Bearer {res_ep.token}"}, declared_length=262145
    )
    assert st_big == 400 and json.loads(raw_big)["error"] == "invalid_content_length"
    assert sock_big.incoming_stream.body_reads == []

    fake_reranker = types.ModuleType("scope_recall.runtime.local_reranker")
    fake_reranker.handle_rerank_payload = lambda _req: {"scores": [0.7], "model": "hs-rerank-1"}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "scope_recall.runtime.local_reranker", fake_reranker)

    nonce = "abcdef1234567890"
    req_proof = local_endpoint._proof(res_ep.token, "rerank", nonce, hashlib.sha256(valid_body).hexdigest())
    st_ok, hdrs_ok, raw_ok, sock_ok = dispatch_spy(
        valid_body, {local_endpoint._NONCE: nonce, local_endpoint._PROOF: req_proof}
    )
    assert st_ok == 200
    assert any(t is not None and 0 < t <= local_endpoint.RERANK_READ_TIMEOUT_SECONDS for t in sock_ok.timeouts)
    assert sock_ok.timeouts[-1] == local_endpoint._Handler.timeout
    expected_resp_proof = local_endpoint._proof(res_ep.token, "rerank", nonce, hashlib.sha256(raw_ok).hexdigest())
    assert hmac.compare_digest(hdrs_ok[local_endpoint._PROOF.lower()], expected_resp_proof)

    for _ in range(4):
        assert res_ep.rerank_slots.acquire(blocking=False)
    try:
        st_busy, _, raw_busy, sock_busy = dispatch_spy(
            valid_body, {local_endpoint._NONCE: nonce, local_endpoint._PROOF: req_proof}
        )
        assert st_busy == 503 and json.loads(raw_busy)["error"] == "rerank_busy"
        assert sock_busy.incoming_stream.body_reads == []
    finally:
        for _ in range(4):
            res_ep.rerank_slots.release()
    st_free, _, _, _ = dispatch_spy(valid_body, {local_endpoint._NONCE: nonce, local_endpoint._PROOF: req_proof})
    assert st_free == 200


def test_antigravity_prompt_snapshot_handles_over_1mib_gap_and_bounded_context_since(tmp_path: Path, monkeypatch):
    """Over 1 MiB non-USER_INPUT step after step:0 still resolves PreInvocation and context_since bounds read."""
    session = str(uuid4())
    path = tmp_path / session / ".system_generated" / "logs" / "transcript_full.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    prompt_text = "Find deployment IP after massive output"
    user_envelope = f"<USER_REQUEST>\n{prompt_text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>meta"
    user_line = json.dumps(step(0, content=user_envelope, created_at="2026-11-27T09:00:00Z")) + "\n"
    huge_row = step(1, type="GENERIC", source="MODEL", content="X" * 1_049_887, created_at="2026-11-27T09:01:00Z")
    huge_line = json.dumps(huge_row) + "\n"
    assert len(huge_line.encode("utf-8")) > antigravity._AGY_PROMPT_SNAPSHOT_MAX_BYTES
    path.write_text(user_line + huge_line, encoding="utf-8")

    real_open = Path.open
    snapshot_reads: list[int] = []
    context_read_args: list[int] = []

    def tracked_open(self: Path, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        if self == path and args and "rb" in args[0]:
            real_read = handle.read

            def measured_read(n=-1):
                chunk = real_read(n)
                snapshot_reads.append(len(chunk))
                context_read_args.append(n)
                return chunk

            handle.read = measured_read  # type: ignore[method-assign]
        return handle

    monkeypatch.setattr(Path, "open", tracked_open)
    payload = {
        "conversationId": session,
        "workspacePaths": [str(tmp_path)],
        "transcriptPath": str(path),
        "lastUserInput": prompt_text,
        "invocationNum": 0,
        "initialNumSteps": 2,
    }
    normalized = antigravity.normalize(payload, "PreInvocation")
    assert normalized["turn_id"] == "step:0"
    assert normalized["prompt"] == prompt_text
    assert normalized["scope_recall_in_context_since"] == "2026-11-27T09:00:00Z"
    assert snapshot_reads[0] <= 128 * 1024 + 1
    assert max(snapshot_reads[:-1]) <= antigravity._AGY_PROMPT_SNAPSHOT_MAX_BYTES
    assert context_read_args[-1] == transcript._ANTIGRAVITY_CONTEXT_TAIL_BYTES

    with real_open(path, "a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                step(2, type="PLANNER_RESPONSE", source="MODEL", content="Done", created_at="2026-11-27T09:02:00Z")
            )
            + "\n"
        )
        big_tail = step(3, type="GENERIC", source="MODEL", content="Y" * 1_050_000, created_at="2026-11-27T09:02:30Z")
        stream.write(json.dumps(big_tail) + "\n")
    assert antigravity.normalize({**payload, "initialNumSteps": 4}, "PreInvocation") == {}

    # Verify context_since never reads past tail_bytes even if a file grows concurrently past tail_bytes.
    grow_path = tmp_path / "growing.jsonl"
    grow_path.write_bytes((json.dumps({"type": "user", "timestamp": "2026-11-27T08:00:00Z"}) + "\n").encode("utf-8"))
    monkeypatch.setattr(transcript, "_CONTEXT_TAIL_BYTES", 64)
    append_done = False

    def growing_open(self: Path, *args, **kwargs):
        nonlocal append_done
        handle = real_open(self, *args, **kwargs)
        if self == grow_path and args and "rb" in args[0] and not append_done:
            real_read = handle.read

            def concurrent_read(n=-1):
                nonlocal append_done
                assert n == 64
                if not append_done:
                    append_done = True
                    with real_open(grow_path, "ab") as writer:
                        writer.write(b"Z" * 512)
                return real_read(n)

            handle.read = concurrent_read  # type: ignore[method-assign]
        return handle

    monkeypatch.setattr(Path, "open", growing_open)
    transcript.context_since(grow_path, record_format="claude-code")
    assert grow_path.stat().st_size > 512


@pytest.mark.parametrize("separator", [b"\n", b"x"])
def test_antigravity_prompt_at_exact_snapshot_floor(tmp_path: Path, separator: bytes):
    path = tmp_path / "transcript.jsonl"
    prompt = "Find the earlier rollout"
    user = step(1, content=f"<USER_REQUEST>\n{prompt}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>meta")
    user_line = json.dumps(user).encode() + b"\n"
    tail = json.dumps(step(2, type="GENERIC", source="MODEL", content="")).encode() + b"\n"
    tail = tail.replace(b'""', b'"' + b"x" * (transcript.READ_BYTES - len(user_line) - len(tail)) + b'"', 1)
    assert len(user_line + tail) == transcript.READ_BYTES
    path.write_bytes(b"prefix" + separator + user_line + tail)
    result = antigravity._prompt_snapshot(path, 3, prompt)
    if separator == b"\n":
        assert result is not None and result[0].text == prompt
    else:
        assert result is None
