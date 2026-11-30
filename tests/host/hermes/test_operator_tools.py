"""Hermes 0.21.0 operator-tool registration and fail-closed dispatch tests."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scope_recall.adapters.hermes import ScopeRecallHermesAdapter, install_hermes_scope_recall
from scope_recall.adapters.installation import _build_audience_scope_ids


def test_revise_original_event_reports_missing_request_binding(adapter):
    provider, _clock = adapter
    provider.on_turn_start(1, "TEST Atlas beta is March 17", turn_id="TEST-correction")
    provider.observe_pre_llm(user_message="TEST Atlas beta is March 17", turn_id="TEST-correction")
    ref = provider.diagnostics.current_source_refs[0]
    result = json.loads(
        provider.handle_tool_call(
            "revise",
            {
                "protocol_version": "1.1",
                "target_ref": ref,
                "expected_revision": 1,
                "new_value": "March 17",
                "conditions": [],
                "source_evidence_refs": [ref],
                "valid_from": None,
            },
        )
    )
    assert result["error"]["code"] == "ACCESS_DENIED"
    assert result["error"]["field"] == "request_message_binding"
    assert "local memory management" in result["error"]["hint"]


def _payload(text: str, *, key: str) -> dict:
    return {
        "protocol_version": "1.1",
        "source_event_key": key,
        "source_revision": 1,
        "origin": "human_direct",
        "role": "user",
        "content": text,
        "occurred_at": None,
        "recorded_at": "2026-09-06T12:00:00Z",
        "time_precision": "unknown",
        "capture_state": "complete",
        "evidence_refs": [],
    }


def test_inspect_tool_withholds_legacy_secret_and_preserves_clean_content(adapter, monkeypatch):
    from scope_recall.core import events

    provider, _clock = adapter
    core, identity = provider._core, provider._identity
    context = identity.trusted_context()
    with monkeypatch.context() as patch:
        patch.setattr(events, "redact_secret_text", lambda value: (value, 0))
        flagged = core.record_event(
            context,
            _payload("NameOne 密码：Xk9mP2qa", key="TEST-secret"),
            scope_id=identity.local_scope_id,
            remaining_seconds=5,
        ).event_refs[0]
    clean = core.record_event(
        context,
        _payload("NameOne uses green.", key="TEST-clean"),
        scope_id=identity.local_scope_id,
        remaining_seconds=5,
    ).event_refs[0]
    for item, secret in ((flagged, True), (clean, False)):
        reply = json.loads(provider.handle_tool_call("inspect", {"protocol_version": "1.1", "ref": item.ref}))
        assert "result" in reply, reply
        result = reply["result"]
        if secret:
            assert result["value"] is None and result["gaps"] == ["secrets_withheld:1"]
            assert "Xk9mP2qa" not in json.dumps(result, ensure_ascii=False)
        else:
            assert result["value"]["event"]["content"] == "NameOne uses green."


def test_operator_tools_expose_frozen_names_and_strict_boundary(adapter):
    provider, _clock = adapter
    schemas = provider.get_tool_schemas()

    # ``get_tool_schemas`` appends ``trace_tool_schema()`` after the static
    # ``_TOOL_SCHEMAS`` block, so ``trace`` is last here rather than in the
    # middle as on the Codex surface.
    assert [schema["name"] for schema in schemas] == [
        "recall",
        "inspect",
        "profile",
        "entity",
        "revise",
        "forget",
        "status",
        "trace",
        "handoff_write",
        "handoff_list",
        "handoff_accept",
        "handoff_cancel",
    ]
    assert all(schema["parameters"]["additionalProperties"] is False for schema in schemas)

    status = json.loads(provider.handle_tool_call("status", {}))
    assert status["protocol_version"] == "1.1"
    assert status["result"]["session"] == "TEST-session-1"
    assert status["result"]["platform"] == "cli"

    rejected = json.loads(provider.handle_tool_call("status", {"protocol_version": "1.1", "forged_scope": "private"}))
    assert rejected["error"] == {"code": "INPUT_INVALID", "field": "unknown_field"}


def test_cli_mutation_tools_refuse_even_with_persisted_commands(adapter):
    provider, _clock = adapter
    core = provider._core
    identity = provider._identity
    context = identity.trusted_context()

    provider.observe_pre_llm(session_id="TEST-session-1", turn_id="human-1", user_message="我喜欢茶。")
    source_ref, source_revision = provider._current_source_refs[-1].rsplit("@", 1)
    proposal = {
        "protocol_version": "1.1",
        "source_refs": [f"{source_ref}@{source_revision}"],
        "claim_proposals": [
            {
                "kind": "preference",
                "subject": "我",
                "predicate": "喜欢",
                "value_text": "茶",
                "conditions": [],
                "statement_kind": "assertion",
                "valid_from": None,
                "valid_to": None,
                "evidence_spans": [
                    {
                        "source_ref": source_ref,
                        "source_revision": int(source_revision),
                        "quote": "我喜欢茶。",
                    }
                ],
            }
        ],
        "resume_proposals": [],
        "reference_proposals": [],
    }
    claim = core.records.accept_claim_proposals(
        context, proposal, scope_id=identity.local_scope_id, remaining_seconds=5
    ).items[0]

    provider.observe_pre_llm(
        session_id="TEST-session-1",
        turn_id="human-2",
        user_message=f"我喜欢茶这条 {claim.ref} 写错了，改为咖啡/茶。",
    )
    correction_ref = provider._current_source_refs[-1]
    current_before_revision = core.current_claim(context, claim.ref)
    assert current_before_revision is not None
    revised = json.loads(
        provider.handle_tool_call(
            "revise",
            {
                "protocol_version": "1.1",
                "target_ref": claim.ref,
                "expected_revision": current_before_revision.revision,
                "new_value": "咖啡/茶",
                "conditions": [],
                "source_evidence_refs": [correction_ref],
                "valid_from": None,
            },
        )
    )
    assert revised["error"]["field"] == "request_message_binding", revised

    inspected = json.loads(
        provider.handle_tool_call(
            "inspect",
            {
                "protocol_version": "1.1",
                "ref": claim.ref,
            },
        )
    )
    assert inspected["result"]["kind"] == "claim"
    assert inspected["result"]["revision"] == current_before_revision.revision

    provider.observe_pre_llm(
        session_id="TEST-session-1",
        turn_id="human-3",
        user_message=f"忘记 {claim.ref}。",
    )
    forgotten = json.loads(
        provider.handle_tool_call(
            "forget",
            {
                "protocol_version": "1.1",
                "target_refs": [claim.ref],
                "mode": "delete",
                "expected_revisions": {claim.ref: current_before_revision.revision},
            },
        )
    )
    assert forgotten["error"]["field"] == "request_message_binding"
    assert core.current_claim(context, claim.ref).revision == current_before_revision.revision


def test_unbound_revision_refuses_before_value_semantics(adapter):
    """The host's missing request proof precedes the claim's semantic checks."""
    provider, _clock = adapter
    core = provider._core
    context = provider._identity.trusted_context()
    provider.observe_pre_llm(
        session_id="TEST-session-1", turn_id="human-1", user_message="TEST-project CI 是 Jenkins。"
    )
    said = provider._current_source_refs[-1]
    source_ref, source_revision = said.rsplit("@", 1)
    span = {"source_ref": source_ref, "source_revision": int(source_revision), "quote": "TEST-project CI 是 Jenkins。"}
    fact = {"kind": "fact", "subject": "TEST-project", "predicate": "CI", "value_text": "Jenkins", "conditions": []}
    times = {"statement_kind": "assertion", "valid_from": None, "valid_to": None}
    proposal = {"protocol_version": "1.1", "source_refs": [said], "resume_proposals": [], "reference_proposals": []}
    proposal["claim_proposals"] = [{**fact, **times, "evidence_spans": [span]}]
    scope = provider._identity.local_scope_id
    claim = core.records.accept_claim_proposals(context, proposal, scope_id=scope, remaining_seconds=5).items[0]
    provider.observe_pre_llm(
        session_id="TEST-session-1", turn_id="human-2", user_message="更正：TEST-project CI 不是 CircleCI。"
    )
    request = {"protocol_version": "1.1", "target_ref": claim.ref, "expected_revision": claim.revision}
    request |= {"new_value": "不是 CircleCI", "conditions": [], "valid_from": None}
    refused = json.loads(
        provider.handle_tool_call("revise", {**request, "source_evidence_refs": [provider._current_source_refs[-1]]})
    )
    assert refused["error"]["code"] == "ACCESS_DENIED", refused
    assert (claim.state, refused["error"]["field"]) == ("active", "request_message_binding")
    assert "local memory management" in refused["error"]["hint"]


def test_a2a_same_named_mutators_reject_before_private_ref_lookup(hermes_home, initialize_kwargs):
    remote_scope = "scope:remote"
    owner_scope = _build_audience_scope_ids(
        platform="a2a",
        user_id="TEST-owner",
        agent_identity=initialize_kwargs["agent_identity"],
        agent_workspace=initialize_kwargs["agent_workspace"],
        project_id=initialize_kwargs["agent_workspace"],
        conversation_key="group-1",
    )["owner_private"]
    audiences = [
        {
            "platform": "a2a",
            "user_id": "TEST-owner",
            "chat_type": "private",
            "chat_id": "TEST-owner",
            "thread_id": "main",
            "gateway_session_key": "",
            "agent_workspace": "TEST-workspace",
            "allowed_scope_ids": [owner_scope],
            "writable_scope_ids": [owner_scope],
            "capture_scope_id": owner_scope,
            "kind": "owner_private",
        },
        {
            "platform": "a2a",
            "user_id": "TEST-peer",
            "chat_type": "dm",
            "chat_id": "TEST-remote",
            "thread_id": "",
            "gateway_session_key": "",
            "agent_workspace": "TEST-workspace",
            "allowed_scope_ids": [remote_scope],
            "writable_scope_ids": [remote_scope],
            "capture_scope_id": remote_scope,
            "kind": "conversation",
        },
    ]
    _binding, core = install_hermes_scope_recall(
        hermes_home,
        agent_id=initialize_kwargs["agent_identity"],
        platform="a2a",
        user_id="TEST-owner",
        agent_workspace=initialize_kwargs["agent_workspace"],
        audiences=audiences,
        test_mode=False,
    )
    provider = ScopeRecallHermesAdapter(core=core)
    provider.initialize(
        "TEST-a2a-session",
        **dict(
            initialize_kwargs,
            platform="a2a",
            user_id="TEST-peer",
            chat_type="dm",
            chat_id="TEST-remote",
            thread_id="",
        ),
    )
    try:
        for name, args in (
            (
                "revise",
                {
                    "protocol_version": "1.1",
                    "target_ref": "PRIVATE-CLAIM",
                    "expected_revision": 1,
                    "new_value": "leak",
                    "conditions": [],
                    "source_evidence_refs": [],
                    "valid_from": None,
                },
            ),
            (
                "forget",
                {
                    "protocol_version": "1.1",
                    "target_refs": ["PRIVATE-CLAIM"],
                    "mode": "delete",
                    "expected_revisions": {"PRIVATE-CLAIM": 1},
                },
            ),
        ):
            result = json.loads(provider.handle_tool_call(name, args))
            assert result["error"] == {"code": "ACCESS_DENIED", "field": "origin"}
            assert result["origin"] == "memory_reinjection"
            assert "PRIVATE-CLAIM" not in json.dumps(result, ensure_ascii=False)
    finally:
        provider.shutdown()


def test_frozen_hermes_cli_dispatches_registered_status_tool_once():
    """The real Hermes 0.21.0 CLI must execute one local-stub tool round."""

    hermes_root = Path(os.environ.get("SCOPE_RECALL_TEST_HERMES_ROOT", ""))
    hermes_python = Path(os.environ.get("SCOPE_RECALL_TEST_HERMES_PYTHON", ""))
    v6_home = Path(os.environ.get("SCOPE_RECALL_TEST_HERMES_V6_HOME", ""))
    query_file = v6_home.parent / "cli-input.txt"
    if not (hermes_root.is_dir() and hermes_python.is_file() and v6_home.is_dir() and query_file.is_file()):
        import pytest

        pytest.skip("requires the isolated frozen Hermes TEST runtime and prepared v6 home")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            self.server.payloads.append(payload)  # type: ignore[attr-defined]
            if len(self.server.payloads) == 1:  # type: ignore[attr-defined]
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-test-status-1",
                            "type": "function",
                            "function": {
                                "name": "status",
                                "arguments": json.dumps(
                                    {
                                        "protocol_version": "1.1",
                                        "request_id": "cli-status-1",
                                    }
                                ),
                            },
                        }
                    ],
                }
                finish = "tool_calls"
            else:
                message = {"role": "assistant", "content": "TEST-G0-HERMES-TOOL-ROUND-OK"}
                finish = "stop"
            body = json.dumps(
                {
                    "id": "chatcmpl-test-hermes-tool",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 29992), Handler)
    server.payloads = []  # type: ignore[attr-defined]
    server.timeout = 0.5
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set() and len(server.payloads) < 2:  # type: ignore[attr-defined]
            server.handle_request()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        repo = Path(__file__).parents[3]
        env = dict(os.environ)
        env.update(
            {
                "HERMES_HOME": str(v6_home),
                "PYTHONPATH": os.pathsep.join((str(repo), str(hermes_root))),
                "SCOPE_RECALL_TEST_G0_LOCAL_TOKEN": "test-local-token",
            }
        )
        completed = subprocess.run(
            [
                str(hermes_python),
                "-B",
                "-m",
                "hermes_cli.main",
                "chat",
                "--query-file",
                str(query_file),
                "-Q",
                "--source",
                "cli",
                "--provider",
                "g0-local-zero",
                "--toolsets",
                "memory",
            ],
            cwd=str(repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=45,
        )
    finally:
        stop.set()
        server.server_close()
        thread.join(timeout=2)

    assert completed.returncode == 0, completed.stderr
    assert len(server.payloads) == 2  # type: ignore[attr-defined]
    first = server.payloads[0]  # type: ignore[attr-defined]
    assert '"name": "status"' in json.dumps(first.get("tools"), ensure_ascii=False), first.get("tools")
    second = server.payloads[1]  # type: ignore[attr-defined]
    assert any(
        message.get("role") == "tool" and "cli-status-1" in str(message.get("content"))
        for message in second.get("messages", [])
    )
    assert "TEST-G0-HERMES-TOOL-ROUND-OK" in completed.stdout
    capture_path = os.environ.get("SCOPE_RECALL_TEST_HERMES_TOOL_CAPTURE")
    if capture_path:

        def digest(value: object) -> str:
            encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

        status_schema = next(
            tool
            for tool in first.get("tools", [])
            if tool.get("name") == "status" or tool.get("function", {}).get("name") == "status"
        )
        tool_result = next(
            message["content"]
            for message in second.get("messages", [])
            if message.get("role") == "tool" and "cli-status-1" in str(message.get("content"))
        )
        capture = {
            "request_count": len(server.payloads),  # type: ignore[attr-defined]
            "status_schema_sha256": digest(status_schema),
            "status_tool_call_arguments_sha256": digest(
                {
                    "protocol_version": "1.1",
                    "request_id": "cli-status-1",
                }
            ),
            "status_tool_result_sha256": hashlib.sha256(str(tool_result).encode("utf-8")).hexdigest(),
            "final_public_output": "TEST-G0-HERMES-TOOL-ROUND-OK",
            "final_public_output_sha256": hashlib.sha256(b"TEST-G0-HERMES-TOOL-ROUND-OK").hexdigest(),
        }
        destination = Path(capture_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(capture, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _untyped_properties(schema, trail=()):
    found = []
    if not isinstance(schema, dict):
        return found
    for name, spec in (schema.get("properties") or {}).items():
        if (
            isinstance(spec, dict)
            and "type" not in spec
            and not any(key in spec for key in ("anyOf", "oneOf", "allOf", "$ref"))
        ):
            found.append("/".join((*trail, name)))
        found.extend(_untyped_properties(spec, (*trail, name)))
    for key in ("items", "additionalProperties"):
        if isinstance(schema.get(key), dict):
            found.extend(_untyped_properties(schema[key], (*trail, key)))
    return found


def test_every_tool_parameter_declares_a_type_for_a_strict_provider(adapter):
    """Kimi Code's k3 endpoint refuses a tool whose parameter has no explicit
    type, and every tool travels with every request, so one untyped parameter
    (the trace tool's direction enum, say) fails all chat on that route.  The
    tools a host receives are checked here as a set."""
    provider, _clock = adapter
    for schema in provider.get_tool_schemas():
        assert _untyped_properties(schema["parameters"]) == [], schema["name"]


def _refused_by_gemini(schema, trail=()):
    """Declarations Gemini refuses: an array without ``items``, a type list's array included, and structure beside a
    type list of several types, which Hermes turns into an ``anyOf`` of bare branches with the structure left on the
    parent before Gemini reads it."""
    found = []
    if not isinstance(schema, dict):
        return found
    declared = schema.get("type")
    union = isinstance(declared, list) and len([kind for kind in declared if kind != "null"]) > 1
    if (declared == "array" or (isinstance(declared, list) and "array" in declared)) and "items" not in schema:
        found.append(("/".join(trail) or "<root>") + ": array without items")
    if union and any(key in schema for key in ("properties", "items", "required")):
        found.append(("/".join(trail) or "<root>") + ": structure beside a type list")
    for name, spec in (schema.get("properties") or {}).items():
        found.extend(_refused_by_gemini(spec, (*trail, name)))
    for key in ("items", "additionalProperties"):
        found.extend(_refused_by_gemini(schema.get(key), (*trail, key)))
    for key in ("anyOf", "oneOf", "allOf"):
        for index, branch in enumerate(schema.get(key) or ()):
            found.extend(_refused_by_gemini(branch, (*trail, f"{key}[{index}]")))
    return found


def test_every_tool_declaration_is_one_gemini_accepts(adapter):
    """Every tool travels with every request, and Gemini refuses the request for one declaration it cannot read.
    ``new_value`` declares what the core takes: the new value's text, some of the fact's fields, or null to withdraw
    it."""
    provider, _clock = adapter
    schemas = {schema["name"]: schema for schema in provider.get_tool_schemas()}
    for name, schema in schemas.items():
        assert _refused_by_gemini(schema["parameters"]) == [], name
    assert schemas["revise"]["parameters"]["properties"]["new_value"] == {"type": ["string", "object", "null"]}


def test_handoff_provider_uses_existing_tool_dispatch(adapter):
    provider, _clock = adapter
    reply = json.loads(provider.handle_tool_call("handoff_list", {"protocol_version": "1.1"}))
    assert reply["result"]["items"] == []
    assert {"handoff_write", "handoff_list", "handoff_accept", "handoff_cancel"} <= {
        s["name"] for s in provider.get_tool_schemas()
    }
    refused = json.loads(
        provider.handle_tool_call(
            "handoff_accept", {"protocol_version": "1.1", "ref": "TEST-missing", "expected_revision": True}
        )
    )
    assert refused["error"]["code"] == "INPUT_INVALID"


def test_handoff_provider_records_the_bound_host_session(adapter, tmp_path, monkeypatch):
    provider, _clock = adapter
    identity = provider._identity
    monkeypatch.setattr(type(identity), "_agent_workspace_path", lambda self: str(tmp_path))
    context = identity.trusted_context()
    core = provider._core
    source = core.record_event(
        context,
        _payload("TEST layout task", key="TEST-handoff-session"),
        scope_id=identity.local_scope_id,
        remaining_seconds=5,
    ).event_refs[0]
    task = core.episodes(context)[0]
    result = json.loads(
        provider.handle_tool_call(
            "handoff_write",
            dict(
                protocol_version="1.1",
                report=dict(
                    task_ref=task.ref,
                    progress="TEST ready",
                    evidence_refs=[source.ref + "@1"],
                    session_label="TEST-label",
                ),
            ),
        )
    )
    assert result["result"]["sender_session"] == context.session_id


def test_recall_tool_description_names_routing_situations_and_no_match_fallback(adapter):
    from scope_recall.adapters.runtime_wiring import RECALL_CONTEXT_GUIDANCE
    from scope_recall.adapters.tool_common import NO_MATCH_FALLBACK_HINT, note_explicit_recall_fallback
    from scope_recall.contracts import validate_payload

    provider, _clock = adapter
    schemas = {schema["name"]: schema for schema in provider.get_tool_schemas()}
    description = schemas["recall"]["description"]
    assert description.startswith("Use before answering any question that involves the past:")
    assert "earlier user decisions" in description
    assert "transcript search" in description
    assert "no_match" in description
    assert (
        "authoritative" in RECALL_CONTEXT_GUIDANCE or "precedence over raw transcript search" in RECALL_CONTEXT_GUIDANCE
    )

    empty = json.loads(
        provider.handle_tool_call(
            "recall",
            {
                "protocol_version": "1.1",
                "query": "TEST-never-recorded-decision-quasar",
                "mode": "current",
                "max_items": 6,
                "budget_tokens": 1200,
            },
        )
    )
    packet = empty["result"]
    assert packet["status"] == "no_match"
    assert NO_MATCH_FALLBACK_HINT in packet["unmet_needs"]
    validate_payload("recall_packet", packet)

    for blocked_gap in ("entry_state:paused", "private_mode:full", "deadline_exceeded_release_fence"):
        blocked_packet = {**packet, "gaps": [blocked_gap], "unmet_needs": []}
        note_explicit_recall_fallback(blocked_packet, budget_tokens=1200)
        assert blocked_packet["unmet_needs"] == []


def test_pre_api_request_and_capture_hooks_quietly_skip_ungranted_and_readonly_audiences(tmp_path):
    """Hermes 0.23.3 pre_api_request and capture hooks skip sessions whose writable_scope_ids are empty."""
    from scope_recall.adapters.hermes.hooks import _global_callback, _register_adapter_instance
    from scope_recall.adapters.hermes.installation import build_installation_manifest, write_installation_manifest

    home = tmp_path / "TEST-hermes-wecom"
    home.mkdir()
    ro_scope = "scope:TEST-wecom-readonly"
    base = build_installation_manifest(home, agent_id="TEST-agent", agent_workspace="hermes", test_mode=True)
    readonly_group = {
        "platform": "wecom",
        "user_id": "TEST-viewer",
        "chat_type": "group",
        "chat_id": "TEST-room-1",
        "thread_id": "",
        "gateway_session_key": "",
        "agent_workspace": "hermes",
        "kind": "conversation",
        "allowed_scope_ids": [ro_scope],
        "writable_scope_ids": [],
        "capture_scope_id": "",
    }
    manifest = type(base)(
        **{
            **base.__dict__,
            "scope_ids": frozenset({*base.scope_ids, ro_scope}),
            "audiences": (*base.audiences, readonly_group),
        }
    )
    write_installation_manifest(manifest)
    from scope_recall.core import CoreConfig, MemoryCore

    MemoryCore(CoreConfig(manifest.to_binding())).initialize()

    pre_api = _global_callback("pre_api_request")
    post_tool = _global_callback("post_tool_call")
    post_llm = _global_callback("post_llm_call")

    for session_id, user_id in (
        ("TEST-wecom-ungranted", "TEST-other-colleague"),
        ("TEST-wecom-readonly", "TEST-viewer"),
    ):
        provider = ScopeRecallHermesAdapter()
        provider.initialize(
            session_id,
            hermes_home=str(home),
            agent_identity="TEST-agent",
            agent_workspace="hermes",
            platform="wecom",
            user_id=user_id,
            chat_type="group",
            chat_id="TEST-room-1",
            thread_id="",
        )
        _register_adapter_instance(provider)
        try:
            assert not provider._identity.writable_scope_ids
            provider.on_turn_start(1, "TEST group question", session_id=session_id, turn_id="turn-1")
            assert provider.prefetch("TEST group question", session_id=session_id) == ""
            v0233_payload = {
                "hermes_home": str(home),
                "session_id": session_id,
                "platform": "wecom",
                "turn_id": "turn-1",
                "api_request_id": "req-1",
                "task_id": "task-1",
                "started_at": 100.0,
                "retry_count": 0,
                "user_message": "TEST group question",
                "conversation_history": [
                    {"role": "user", "content": "TEST group question", "message_uid": "uid-1", "timestamp": 100.0}
                ],
                "request_messages": [{"role": "user", "content": "TEST group question"}],
            }
            pre_api(**v0233_payload)
            assert provider._native_requests.current is None
            post_tool(
                hermes_home=str(home),
                session_id=session_id,
                platform="wecom",
                turn_id="turn-1",
                tool_call_id="call-1",
                tool_name="search",
                result="ok",
                status="success",
            )
            post_llm(
                hermes_home=str(home),
                session_id=session_id,
                platform="wecom",
                turn_id="turn-1",
                user_message="TEST group question",
                assistant_response="TEST reply",
                conversation_history=v0233_payload["conversation_history"],
            )
            provider.on_memory_write("add", "memory", "TEST note", {"session_id": session_id, "write_origin": "user"})
            provider.sync_turn(
                "TEST group question",
                "TEST reply",
                session_id=session_id,
                messages=v0233_payload["conversation_history"],
            )
        finally:
            provider.shutdown()
        assert provider.diagnostics.shutdown_state.get("durable_capture_status") != "unknown"


def test_group_speaker_eviction_and_uninitialized_turn_hooks(tmp_path):
    """Evicted group speakers yield senderless hooks to the new speaker; uninitialized turns stay quiet."""
    import pytest
    from scope_recall.adapters.hermes import HermesIdentityError
    from scope_recall.adapters.hermes.hooks import _active_adapter, _global_callback, _register_adapter_instance
    from scope_recall.adapters.hermes.installation import build_installation_manifest, write_installation_manifest
    from scope_recall.adapters.hermes.remote import RemoteHermesProvider
    from scope_recall.adapters.hermes.remote_handler import check_private, handle_hook
    from scope_recall.core import CoreConfig, MemoryCore

    home = tmp_path / "TEST-hermes-group"
    home.mkdir()
    group_scope = "scope:TEST-wecom-group"
    base = build_installation_manifest(home, agent_id="TEST-agent", agent_workspace="hermes", test_mode=True)
    owner_group = {
        "platform": "wecom",
        "user_id": "TEST-owner",
        "chat_type": "group",
        "chat_id": "TEST-room-shared",
        "thread_id": "",
        "gateway_session_key": "",
        "agent_workspace": "hermes",
        "kind": "conversation",
        "allowed_scope_ids": [group_scope],
        "writable_scope_ids": [group_scope],
        "capture_scope_id": group_scope,
    }
    manifest = type(base)(
        **{
            **base.__dict__,
            "scope_ids": frozenset({*base.scope_ids, group_scope}),
            "owner_principals": (*base.owner_principals, {"platform": "wecom", "user_id": "TEST-owner"}),
            "audiences": (*base.audiences, owner_group),
        }
    )
    write_installation_manifest(manifest)
    MemoryCore(CoreConfig(manifest.to_binding())).initialize()

    shared_session = "TEST-shared-group-session"
    colleague = ScopeRecallHermesAdapter()
    owner = ScopeRecallHermesAdapter()
    try:
        colleague.initialize(
            shared_session,
            hermes_home=str(home),
            agent_identity="TEST-agent",
            agent_workspace="hermes",
            platform="wecom",
            user_id="TEST-colleague",
            chat_type="group",
            chat_id="TEST-room-shared",
            thread_id="",
        )
        _register_adapter_instance(colleague)
        owner.initialize(
            shared_session,
            hermes_home=str(home),
            agent_identity="TEST-agent",
            agent_workspace="hermes",
            platform="wecom",
            user_id="TEST-owner",
            chat_type="group",
            chat_id="TEST-room-shared",
            thread_id="",
        )
        _register_adapter_instance(owner)
        # Before pre_llm_call disambiguates, differing user_ids refuse senderless ambiguity.
        assert _active_adapter({"hermes_home": str(home), "session_id": shared_session, "platform": "wecom"}) is None
        # pre_llm_call with sender_id retires the evicted colleague speaker so senderless hooks route to owner.
        _global_callback("pre_llm_call")(
            hermes_home=str(home),
            session_id=shared_session,
            platform="wecom",
            sender_id="TEST-owner",
            turn_id="turn-owner-1",
            user_message="TEST owner group turn",
        )
        assert _active_adapter({"hermes_home": str(home), "session_id": shared_session}) is owner
    finally:
        colleague.shutdown()
        owner.shutdown()

    # An unprincipaled api_server session fails initialize cleanly, then stays quiet across turn hooks.
    uninitialized = ScopeRecallHermesAdapter()
    with pytest.raises(HermesIdentityError):
        uninitialized.initialize(
            "TEST-api-server",
            hermes_home=str(home),
            agent_identity="TEST-agent",
            agent_workspace="hermes",
            platform="api_server",
        )
    uninitialized.on_turn_start(1, "TEST prompt", session_id="TEST-api-server")
    assert uninitialized.prefetch("TEST prompt", session_id="TEST-api-server") == ""
    assert uninitialized.on_pre_compress([]) == ""
    uninitialized.on_session_switch("TEST-api-server-2")
    uninitialized.shutdown()

    # Local is_sender and remote matches_hook recognize user_id_alt and CLI default 'local'.
    feishu_local = ScopeRecallHermesAdapter()
    feishu_local.initialize(
        "TEST-feishu-local",
        hermes_home=str(home),
        agent_identity="TEST-agent",
        agent_workspace="hermes",
        platform="feishu",
        user_id="ou_1",
        user_id_alt="on_1",
        chat_type="dm",
        chat_id="oc_1",
    )
    try:
        assert feishu_local._require_identity().is_sender("on_1")
    finally:
        feishu_local.shutdown()

    remote = RemoteHermesProvider({"config": home / "remote.json"})
    remote.initialize(
        "TEST-remote-session", hermes_home=str(home), platform="feishu", user_id="ou_1", user_id_alt="on_1"
    )
    assert remote.matches_hook({"session_id": "TEST-remote-session", "platform": "feishu", "sender_id": "on_1"})
    remote.shutdown()

    remote_cli = RemoteHermesProvider({"config": home / "remote.json"})
    remote_cli.initialize("TEST-remote-cli", hermes_home=str(home), platform="cli")
    assert remote_cli.matches_hook({"session_id": "TEST-remote-cli", "platform": "cli", "sender_id": "local"})
    remote_cli.shutdown()

    bad_remote = {
        "binding": {
            "session_id": "TEST-s",
            "platform": "api_server",
            "agent_identity": "TEST-agent",
            "agent_workspace": "hermes",
        }
    }
    assert handle_hook(home, {"payload": bad_remote})["reason"] == "ungranted_route"
    assert check_private(home, {"hermes": bad_remote})["reason"] == "ungranted_route"

    switched_remote = {
        "binding": {
            "session_id": "TEST-s-valid",
            "platform": "wecom",
            "user_id": "TEST-owner",
            "chat_type": "dm",
            "chat_id": "TEST-dm",
            "agent_identity": "TEST-agent",
            "agent_workspace": "hermes",
        },
        "events": [
            {
                "method": "on_session_switch",
                "at": "2026-03-01T00:00:00Z",
                "values": {"new_session_id": "TEST-s-api", "platform": "api_server", "user_id": ""},
            }
        ],
    }
    assert handle_hook(home, {"payload": switched_remote})["reason"] == "ungranted_route"
    assert check_private(home, {"hermes": switched_remote})["reason"] == "ungranted_route"
