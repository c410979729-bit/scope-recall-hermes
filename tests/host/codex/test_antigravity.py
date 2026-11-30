"""Antigravity hooks, installations and real transports on synthetic shared entries."""

import asyncio
import hashlib
import json
import os
import socket
import sqlite3
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import pytest
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from scope_recall.adapters.clients import antigravity, remote_client, remote_server
from scope_recall.adapters.clients.config import CodexConfigError, load_remote_client, load_shared_client
from scope_recall.adapters.clients.handler import CodexHookHandler
from scope_recall.adapters.hermes.installation import build_installation_manifest
from scope_recall.adapters.shared_entries import (
    attach_shared_entry,
    attach_shared_record,
    client_entry_record,
    new_shared_payload,
    read_shared_payload,
    write_shared_payload,
)
from scope_recall.maintenance.install import apply_install, apply_uninstall, plan_install, plan_uninstall

from tests.unit.test_antigravity_record import step

NOW = "2026-11-17T08:00:00Z"
TEXT = "TEST atlas launch code is BLUEBIRD-17."


@pytest.fixture
def entries(tmp_path, monkeypatch):
    """Two locally authorized entries share one synthetic scope; no model runtime is attached."""
    monkeypatch.setattr(CodexHookHandler, "ensure_runtime", lambda *a, **k: None)
    root = tmp_path / "store"
    write_shared_payload(root, new_shared_payload(root, agent_id="TEST-agent"))
    seed = tmp_path / "seed"
    seed.mkdir()
    attach_shared_entry(
        root,
        build_installation_manifest(
            seed, agent_id="TEST-agent", user_id="TEST-owner", agent_workspace="TEST-workspace"
        ),
        entry_id="seed",
        display_name="TEST seed",
        now=NOW,
    )
    scope = next(row for row in read_shared_payload(root)["entries"][0]["audiences"] if row["kind"] == "owner_private")
    homes = [tmp_path / name for name in ("one", "two")]
    for index, home in enumerate(homes):
        attach_shared_record(
            root,
            client_entry_record(
                host="antigravity",
                home=home,
                entry_id=f"test-ag-{index}",
                display_name="TEST Antigravity",
                attached_at=NOW,
                allowed_scope_ids=scope["allowed_scope_ids"],
                writable_scope_ids=scope["writable_scope_ids"],
                capture_scope_id=scope["capture_scope_id"],
            ),
            now=NOW,
        )
    return root, homes


def native(home, text=TEXT, *, session=None, index=0):
    """Create only synthetic native steps in an isolated entry home."""
    session = session or str(uuid4())
    path = home / "antigravity" / "brain" / session / ".system_generated" / "logs" / "transcript_full.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        content = f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>TEST host context"
        stream.write(json.dumps(step(index, content=content)) + "\n")
    return dict(
        conversationId=session,
        workspacePaths=[str(home)],
        transcriptPath=str(path),
        lastUserInput=text,
        invocationNum=0,
        initialNumSteps=index + 1,
    )


def rows(root):
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        return db.execute("SELECT role, content, origin FROM source_events ORDER BY rowid").fetchall()


def test_long_record_recalls_from_complete_tail_and_honors_compaction(tmp_path, monkeypatch):
    from scope_recall.adapters.clients.boundary import IN_CONTEXT_FIELD

    raw = native(tmp_path, text="earlier", index=0)
    path = Path(raw["transcriptPath"])
    checkpoint = step(1, type="CHECKPOINT", source="SYSTEM", created_at="2026-11-17T08:05:00Z")
    # Exceed the 256 KiB prompt-lookup tail window after a compaction to prove context_since is not truncated.
    heavy_output = step(
        2, type="GENERIC", source="MODEL", content="x" * (300 * 1024), created_at="2026-11-17T08:05:30Z"
    )
    latest = step(3, content=TEXT, created_at="2026-11-17T08:06:00Z")
    with path.open("a", encoding="utf-8") as log:
        for row in (checkpoint, heavy_output, latest):
            log.write(json.dumps(row) + "\n")
    result = antigravity.normalize(dict(raw, initialNumSteps=4, lastUserInput=TEXT), "PreInvocation")
    assert result["prompt"] == TEXT and result["turn_id"] == "step:3"
    assert result[IN_CONTEXT_FIELD] == checkpoint["created_at"]

    # When the record exceeds READ_BYTES with no compaction in the bounded tail, context_since omits IN_CONTEXT_FIELD.
    monkeypatch.setattr(antigravity.transcript, "READ_BYTES", 4096)
    uncompacted = native(tmp_path / "uncompacted", text="start", index=0)
    uncompacted_path = Path(uncompacted["transcriptPath"])
    with uncompacted_path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(step(1, type="GENERIC", source="MODEL", content="y" * 8192)) + "\n")
        log.write(json.dumps(step(2, content=TEXT, created_at="2026-11-17T08:07:00Z")) + "\n")
    clipped = antigravity.normalize(dict(uncompacted, initialNumSteps=3, lastUserInput=TEXT), "PreInvocation")
    assert clipped["prompt"] == TEXT and IN_CONTEXT_FIELD not in clipped


def test_loopback_resident_recall_skips_eager_hook_runtime_attach(tmp_path, monkeypatch):
    root = tmp_path / "store"
    write_shared_payload(root, new_shared_payload(root, agent_id="TEST-agent"))
    seed = tmp_path / "seed"
    seed.mkdir()
    attach_shared_entry(
        root,
        build_installation_manifest(
            seed, agent_id="TEST-agent", user_id="TEST-owner", agent_workspace="TEST-workspace"
        ),
        entry_id="seed",
        display_name="TEST seed",
        now=NOW,
    )
    scope = next(row for row in read_shared_payload(root)["entries"][0]["audiences"] if row["kind"] == "owner_private")
    home = tmp_path / "ag-home"
    attach_shared_record(
        root,
        client_entry_record(
            host="antigravity",
            home=home,
            entry_id="test-ag-resident",
            display_name="TEST Antigravity Resident",
            attached_at=NOW,
            allowed_scope_ids=scope["allowed_scope_ids"],
            writable_scope_ids=scope["writable_scope_ids"],
            capture_scope_id=scope["capture_scope_id"],
        ),
        now=NOW,
    )
    attached_calls: list[int] = []
    monkeypatch.setattr(CodexHookHandler, "ensure_runtime", lambda self, *a, **k: attached_calls.append(1))

    raw = native(home, text="Check resident deferral.")
    with closing(CodexHookHandler.from_home(str(home), "antigravity")) as hook:
        hook.resident_recall = lambda *_a, **_kw: (
            {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "TEST-warm-memory"}},
            {"recall_vectors": True, "recall_vector_gap": None},
        )
        out = hook.handle_payload(antigravity.normalize(raw, "PreInvocation"))
        assert "TEST-warm-memory" in json.dumps(antigravity.answer(out, "PreInvocation"))
        assert attached_calls == []

        # If the resident server reports a local vector fault, the hook attaches its own runtime lazily before fallback.
        second = native(home, text="Fallback after local vector fault.", session=raw["conversationId"], index=1)
        hook.resident_recall = lambda *_a, **_kw: (
            {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "TEST-lexical-fallback"}},
            {"recall_vectors": False, "recall_vector_gap": "vector_unavailable"},
        )
        out2 = hook.handle_payload(antigravity.normalize(second, "PreInvocation"))
        assert "TEST-lexical-fallback" in json.dumps(antigravity.answer(out2, "PreInvocation"))
        assert attached_calls == [1]


def test_boundary_flushed_while_preinvocation_is_waiting(tmp_path):
    raw = native(tmp_path, text="before")
    path = Path(raw["transcriptPath"])

    def flush():
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(step(1, content=TEXT)) + "\n")

    writer = threading.Timer(0.03, flush)
    writer.start()
    try:
        result = antigravity.normalize(dict(raw, initialNumSteps=2, lastUserInput=TEXT), "PreInvocation")
    finally:
        writer.join()
    assert result["prompt"] == TEXT and result["turn_id"] == "step:1"


def test_reset_invocation_counter_does_not_replay_a_turn_already_answered(tmp_path):
    raw = native(tmp_path)
    path = Path(raw["transcriptPath"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(step(1, type="PLANNER_RESPONSE", source="MODEL", content="TEST first reply")) + "\n")
        stream.write(json.dumps(step(2, type="CHECKPOINT", source="SYSTEM")) + "\n")
    assert antigravity.normalize(dict(raw, initialNumSteps=3), "PreInvocation") == {}

    # Resubmitting the same text is a new native occurrence.
    again = native(tmp_path, session=raw["conversationId"], index=3)
    assert antigravity.normalize(again, "PreInvocation")["turn_id"] == "step:3"


def test_native_prompt_repeats_and_identical_occurrences(entries):
    root, homes = entries
    raw = native(homes[0])
    with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity")) as hook:
        first = antigravity.normalize(raw, "PreInvocation")
        assert first["prompt"] == TEXT
        hook.handle_payload(first)
        for invocation in (1, 2):
            assert antigravity.normalize(dict(raw, invocationNum=invocation), "PreInvocation") == {}
        again = native(homes[0], session=raw["conversationId"], index=2)
        hook.handle_payload(antigravity.normalize(again, "PreInvocation"))
        path = Path(raw["transcriptPath"])
        with path.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    step(
                        3,
                        content="TEST visible reply",
                        type="PLANNER_RESPONSE",
                        source="MODEL",
                        thinking="TEST hidden reasoning",
                    )
                )
                + "\n"
            )
            stream.write(json.dumps(step(4, content="TEST generated", type="GENERIC", source="MODEL")) + "\n")
        hook.handle_payload(antigravity.normalize(again, "PostInvocation"))
        hook.handle_payload(antigravity.normalize(again, "Stop"))
    stored = rows(root)
    assert stored == [
        ("user", TEXT, "human_direct"),
        ("user", TEXT, "human_direct"),
        ("assistant", "TEST visible reply", "assistant_visible"),
    ]
    assert not list(homes[0].rglob("*.sqlite3"))
    assert load_shared_client(homes[0], "antigravity").local_account_attested
    assert not load_remote_client(homes[0], "antigravity").local_account_attested


def test_local_account_pin_cannot_be_borrowed_by_another_process(entries, monkeypatch):
    from scope_recall.adapters.clients.identity import capture_owner_principal
    from scope_recall.core import entry_control

    from tests.host.test_local_account_pin import other_account

    _root, homes = entries
    remote = load_remote_client(homes[0], "antigravity")
    monkeypatch.setattr(entry_control, "process_account_id", other_account)
    with pytest.raises(CodexConfigError):
        load_shared_client(homes[0], "antigravity")
    assert capture_owner_principal(remote).resolution == "unresolved"


def test_missing_or_new_incomplete_boundary_never_reuses_user_input(entries):
    root, homes = entries
    payload = native(homes[0])
    assert "prompt" not in antigravity.normalize(dict(payload, initialNumSteps=2), "PreInvocation")
    with Path(payload["transcriptPath"]).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(step(1, status="RUNNING")) + "\n")
    normalized = antigravity.normalize(dict(payload, initialNumSteps=2), "PreInvocation")
    assert "prompt" not in normalized
    with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity")) as hook:
        hook.handle_payload(normalized)
    assert rows(root) == []
    assert antigravity.normalize_bytes(b"bad", "PreInvocation") == b"{}"
    assert antigravity.answer({"hookSpecificOutput": {"additionalContext": "TEST memory"}}, "PreInvocation") == {
        "injectSteps": [{"ephemeralMessage": "TEST memory"}]
    }
    assert antigravity.answer({"decision": "continue"}, "Stop") == {}


@pytest.mark.parametrize("original", ["2026-01-02T09:00:00Z", None])
@pytest.mark.parametrize("private_mode", ["full", "read-only"])
def test_ingress_checks_the_native_prompt_time(monkeypatch, original, private_mode):
    """An old forwarder supplies a new hook clock for an input it observed earlier."""
    from types import SimpleNamespace

    observed = "2026-01-02T10:00:00Z"
    payload = {"hook_event_name": "UserPromptSubmit", "session_id": "TEST-session", "prompt": "TEST question"}
    if original is not None:
        payload["occurred_at"] = original
    checked = {}

    def decision(_config, request):
        checked.update(zip(request["times"], request["clocks"], strict=True))
        blocked = [moment != observed for moment in request["times"]]
        return {
            "mode": "none",
            "private_rules": True,
            "capture_blocked": False,
            "recall_blocked": False,
            "decisions": blocked,
            "full_decisions": [value and private_mode == "full" for value in blocked],
        }

    monkeypatch.setattr(remote_server, "private_check", decision)
    _, refused, _ = remote_server._checked_body(
        SimpleNamespace(host="antigravity"), {"payload": payload, "observed_at": observed, "clock": {"fresh": True}}
    )
    assert refused
    assert checked[original] is None


@pytest.mark.parametrize("key", ["parentConversationId", "rootConversationId"])
def test_delegated_runs_are_not_human_claims(entries, key):
    root, homes = entries
    raw = native(homes[0]) | {key: str(uuid4())}
    for event in antigravity.EVENTS:
        assert antigravity.normalize(raw, event) == {}
    assert rows(root) == []


def test_two_entries_recall_before_invocation(entries):
    root, homes = entries
    first = native(homes[0])
    with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity")) as hook:
        hook.handle_payload(antigravity.normalize(first, "PreInvocation"))
    words = "What is the TEST atlas launch code?"
    same_session = native(homes[0], words, session=first["conversationId"], index=1)
    with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity")) as hook:
        result = hook.handle_payload(antigravity.normalize(same_session, "PreInvocation"))
    assert "BLUEBIRD-17" not in json.dumps(antigravity.answer(result, "PreInvocation"))
    question = native(homes[1], words)
    with closing(CodexHookHandler.from_home(str(homes[1]), "antigravity")) as hook:
        result = hook.handle_payload(antigravity.normalize(question, "PreInvocation"))
    assert "BLUEBIRD-17" in json.dumps(antigravity.answer(result, "PreInvocation"))
    assert len(rows(root)) == 3


def test_install_preserves_foreign_settings_and_disabled_then_uninstalls(entries):
    from scope_recall.maintenance.doctor import check_host_registration

    _root, homes = entries
    home = homes[0]
    config = home / "config"
    config.mkdir()
    other = {"other": {"PreInvocation": [{"command": "TEST other"}], "enabled": False}}
    (config / "hooks.json").write_text(json.dumps(other), encoding="utf-8")
    (config / "mcp_config.json").write_text(
        json.dumps({"mcpServers": {"other": {"command": "TEST-other"}}}), encoding="utf-8"
    )
    options = dict(
        host="antigravity",
        target_plugin_dir=home,
        instance_root=home,
        python_executable=Path(sys.executable),
        agent_id="TEST-agent",
        test_mode=False,
        project_root=None,
    )
    plan = plan_install(**options)
    assert not plan.conflicts
    apply_install(plan)
    assert check_host_registration("antigravity", home) == "registered"
    hooks = json.loads((config / "hooks.json").read_text())
    assert hooks["other"] == other["other"]
    hooks["scope-recall"]["enabled"] = False
    (config / "hooks.json").write_text(json.dumps(hooks), encoding="utf-8")
    mcp = json.loads((config / "mcp_config.json").read_text())
    mcp["mcpServers"]["scope-recall"]["disabled"] = True
    (config / "mcp_config.json").write_text(json.dumps(mcp), encoding="utf-8")
    apply_install(plan_install(**options))
    assert json.loads((config / "hooks.json").read_text())["scope-recall"]["enabled"] is False
    assert json.loads((config / "mcp_config.json").read_text())["mcpServers"]["scope-recall"]["disabled"] is True
    assert check_host_registration("antigravity", home) == "not_selected"
    uninstall = plan_uninstall(target_plugin_dir=home, instance_root=home)
    assert not uninstall.conflicts
    apply_uninstall(uninstall)
    assert json.loads((config / "hooks.json").read_text()) == other
    assert json.loads((config / "mcp_config.json").read_text()) == {"mcpServers": {"other": {"command": "TEST-other"}}}


async def protocol(args):
    """Exercise initialize, tools/list and actual tool calls over an owned stdio pipe."""
    env = dict(os.environ)
    repo = Path(__file__).parents[3]
    env["PYTHONPATH"] = os.pathsep.join((str(repo), env.get("PYTHONPATH", "")))
    async with stdio_client(StdioServerParameters(command=sys.executable, args=args, env=env, cwd=str(repo))) as (
        read,
        write,
    ):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            assert {"recall", "status"} <= names
            assert not {"revise", "forget", "propose_memory"} & names
            result = await session.call_tool(
                "recall",
                {
                    "protocol_version": "1.1",
                    "request_id": "TEST-recall",
                    "query": "TEST atlas launch code",
                    "mode": "current",
                    "max_items": 6,
                    "budget_tokens": 1200,
                },
            )
            assert not result.is_error and "BLUEBIRD-17" in str(result)
            for metadata in (
                {},
                {"conversationId": str(uuid4()), "threadId": str(uuid4())},
                {"conversationId": str(uuid4()), "witness": {"issued_at": "2000-01-01T00:00:00Z"}},
            ):
                # The host has no native request-binding contract. Neither an
                # unknown conversation nor a claimed witness unlocks mutations.
                refused = await session.call_tool(
                    "forget", {"protocol_version": "1.1", "targets": ["unknown"]}, meta=metadata
                )
                assert refused.is_error


def test_remote_install_uninstall_has_no_embedded_token(served):
    from scope_recall.maintenance import install_remote

    _root, homes, config = served
    home = config["state_dir"] / "host"
    home.mkdir()
    result = install_remote.install(config, home)
    assert len(result["written"]) == 2
    token = config["token_file"].read_text()
    assert all(token not in Path(path).read_text() for path in result["written"])
    hooks = home / "config" / "hooks.json"
    value = json.loads(hooks.read_text())
    value["other"] = {"enabled": False}
    hooks.write_text(json.dumps(value), encoding="utf-8")
    config["token_file"].unlink()
    removed = install_remote.install(config, home, remove=True)
    assert len(removed["backups"]) == 2
    assert json.loads(hooks.read_text()) == {"other": {"enabled": False}}
    assert not json.loads((home / "config" / "mcp_config.json").read_text())["mcpServers"]
    assert not list(home.rglob("*.sqlite3"))


def test_remote_filters_secrets_before_transport_and_checks_private(served, monkeypatch):
    import http.client

    _root, _homes, config = served
    secret = "sk-" + "TESTsyntheticcredential" * 3
    text = f"TEST before <private>TEST hidden</private> after api_key={secret}"
    payload = native(config["state_dir"], text)
    observed, checks = [], []
    request = http.client.HTTPConnection.request
    check = remote_client._private_check

    def checked(*args, **kwargs):
        checks.append(True)
        return check(*args, **kwargs)

    def sent(connection, method, path, body=None, *args, **kwargs):
        # The privacy preflight sends metadata; only the hook may carry text.
        # Observe the HTTP write after the connected privacy check has run.
        if path.endswith("/hook"):
            observed.append(body.decode("utf-8"))
        return request(connection, method, path, body, *args, **kwargs)

    monkeypatch.setattr(remote_client, "_private_check", checked)
    monkeypatch.setattr(http.client.HTTPConnection, "request", sent)
    remote_client.run_hook(config, json.dumps(payload).encode(), event="PreInvocation")
    remote_client.run_hook(config, json.dumps(payload).encode(), event="Stop")
    assert checks and observed
    assert all(secret not in body and "TEST hidden" not in body for body in observed)
    assert not list((config["state_dir"] / "spool").glob("*.json"))
    observed.clear()
    monkeypatch.setattr(remote_client, "_private_check", lambda *a, **k: None)
    remote_client.run_hook(config, json.dumps(payload).encode(), event="PreInvocation")
    assert observed == []


def test_remote_notification_accepted_without_logging_an_error(served, monkeypatch):
    from scope_recall.adapters.clients import remote_mcp

    _root, _homes, cfg = served
    logs = []
    monkeypatch.setattr(remote_client, "_log", lambda _config, message: logs.append(message))
    request = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert remote_mcp.forward(cfg, request, remote_client._post) is None
    assert logs == []


def test_native_hook_entry_subprocess_injects_ephemeral_context(entries):
    import subprocess

    _root, homes = entries
    with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity")) as hook:
        hook.handle_payload(antigravity.normalize(native(homes[0]), "PreInvocation"))
    payload = native(homes[1], "What is the TEST atlas launch code?")
    repo = Path(__file__).parents[3]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(repo), os.environ.get("PYTHONPATH", ""))))
    done = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scope_recall.adapters.clients.hook_entry",
            "--host",
            "antigravity",
            "--home",
            str(homes[1]),
            "--event",
            "PreInvocation",
        ],
        input=json.dumps(payload).encode(),
        capture_output=True,
        timeout=20,
        env=env,
        cwd=repo,
    )
    assert done.returncode == 0, done.stderr.decode(errors="replace")
    answer = json.loads(done.stdout)
    assert set(answer) == {"injectSteps"}
    assert "BLUEBIRD-17" in answer["injectSteps"][0]["ephemeralMessage"]


@pytest.mark.parametrize("conflict", ["foreign_hook", "malformed_hooks", "foreign_mcp"])
def test_install_refuses_foreign_owned_names_without_writes(entries, conflict):
    from scope_recall.maintenance.install_antigravity import files
    from scope_recall.maintenance.install_common import InstallError

    _root, homes = entries
    home = homes[0]
    folder = home / "config"
    folder.mkdir()
    if conflict == "foreign_mcp":
        path, value = folder / "mcp_config.json", {"mcpServers": {"scope-recall": {"command": "TEST-other"}}}
    else:
        path = folder / "hooks.json"
        handlers = None if conflict == "malformed_hooks" else [{"command": "TEST-other"}]
        value = {"scope-recall": {"PreInvocation": handlers}}
    original = json.dumps(value).encode()
    path.write_bytes(original)
    with pytest.raises(InstallError):
        files(home, home, Path(sys.executable))
    assert path.read_bytes() == original


def test_actual_local_stdio_protocol(entries):
    _root, homes = entries
    with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity")) as hook:
        hook.handle_payload(antigravity.normalize(native(homes[0]), "PreInvocation"))
    asyncio.run(
        protocol(["-m", "scope_recall.adapters.clients.mcp_entry", "--host", "antigravity", "--home", str(homes[1])])
    )


@pytest.fixture
def served(entries, tmp_path):
    """One actual authenticated HTTP server, closed and joined at fixture exit."""
    import uvicorn

    root, homes = entries
    with closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    token = "TEST-transport-" + uuid4().hex
    remote_server.write_server_config(
        homes[1], "antigravity", listen="127.0.0.1", port=port, token_sha256=hashlib.sha256(token.encode()).hexdigest()
    )
    config = remote_server.load_server_config(homes[1], "antigravity")
    server = uvicorn.Server(
        uvicorn.Config(remote_server.build_app(config), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    state = tmp_path / "remote"
    state.mkdir()
    (state / "token").write_text(token, encoding="utf-8")
    path = state / "client.json"
    path.write_text(
        json.dumps(
            dict(
                host="antigravity",
                url=f"http://127.0.0.1:{port}",
                token_file=str(state / "token"),
                state_dir=str(state),
            )
        ),
        encoding="utf-8",
    )
    try:
        yield root, homes, remote_client.load_client_config(path)
    finally:
        server.should_exit = True
        thread.join(10)
        assert not thread.is_alive()


def test_loopback_refuses_missing_wrong_capability_and_foreign_host(served):
    import http.client
    from urllib.parse import urlsplit

    _root, homes, config = served
    url = urlsplit(config["url"])
    for headers in ({}, {"Authorization": "Bearer TEST-wrong-entry-capability"}):
        conn = http.client.HTTPConnection(url.hostname, url.port, timeout=5)
        try:
            conn.request(
                "POST",
                "/mcp",
                body='{"jsonrpc":"2.0","id":1,"method":"tools/list"}',
                headers={"Content-Type": "application/json", **headers},
            )
            response = conn.getresponse()
            assert response.status == 401
            response.read()
        finally:
            conn.close()
    with pytest.raises(CodexConfigError, match="host|entry|attachment"):
        load_remote_client(homes[0], "codex")
    missing = dict(config, token_file=config["state_dir"] / "absent-token")
    assert remote_client._post(missing, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, 2, endpoint="/mcp") is None


def test_loopback_capture_shared_recall_and_stdio_shim(served):
    root, homes, config = served
    payload = native(config["state_dir"])
    remote_client.run_hook(config, json.dumps(payload).encode(), event="PreInvocation")
    remote_client.run_hook(config, json.dumps(payload).encode(), event="Stop")
    with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity")) as hook:
        result = hook.handle_payload(
            antigravity.normalize(native(homes[0], "What is TEST atlas launch code?"), "PreInvocation")
        )
    assert "BLUEBIRD-17" in json.dumps(result)
    assert sum(row[1] == TEXT for row in rows(root)) == 1
    assert not list(config["state_dir"].rglob("*.sqlite3"))
    asyncio.run(protocol(["-m", "scope_recall.adapters.codex.remote_client", "mcp", "--config", str(config["config"])]))


def test_hook_cli_rejects_antigravity_with_a_codex_manifest(tmp_path, capsys):
    from scope_recall.adapters.clients import hook_entry

    with pytest.raises(SystemExit) as rejected:
        hook_entry.main(["--host", "antigravity", "--config", str(tmp_path / "codex-installation.json")])
    assert rejected.value.code == 2
    assert "--config is for a local Codex installation" in capsys.readouterr().err


async def _verify_remote_owner_mcp(cfg_path: Path, accepted_ref: str) -> None:
    env = dict(os.environ)
    repo = Path(__file__).parents[3]
    env["PYTHONPATH"] = os.pathsep.join((str(repo), env.get("PYTHONPATH", "")))
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "scope_recall.adapters.codex.remote_client", "mcp", "--config", str(cfg_path)],
        env=env,
        cwd=str(repo),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            prof = await session.call_tool("profile", {"protocol_version": "1.1", "subject": "me"})
            assert not prof.is_error and "19091" in json.dumps(prof.structured_content, ensure_ascii=False)
            refused = await session.call_tool("forget", {"protocol_version": "1.1", "targets": [accepted_ref]})
            assert refused.is_error


def test_remote_owner_attestation_verifies_owner_speech_and_profile_only_when_approved(entries, tmp_path, monkeypatch):
    import uvicorn
    from scope_recall.adapters.clients.identity import capture_owner_principal
    from scope_recall.core import entry_control

    from tests.contract.test_claims import draft
    from tests.host.test_local_account_pin import other_account

    root, homes = entries
    with closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    token = "TEST-owner-attested-" + uuid4().hex
    cmd = ["configure", "--home", str(homes[1]), "--host", "antigravity", "--listen", "127.0.0.1", "--port", str(port)]
    assert remote_server.main([*cmd, "--token-sha256", hashlib.sha256(token.encode()).hexdigest()]) == 0
    assert not remote_server.load_server_config(homes[1], "antigravity").owner_attested
    assert not load_remote_client(homes[1], "antigravity").owner_attested
    assert remote_server.main(["attest-owner", "--home", str(homes[1]), "--host", "antigravity"]) == 0
    srv_cfg = remote_server.load_server_config(homes[1], "antigravity")
    assert srv_cfg.owner_attested is True

    attested_client = load_remote_client(homes[1], "antigravity")
    assert attested_client.local_account_attested is False and attested_client.owner_attested is True
    assert capture_owner_principal(attested_client).resolution == "verified"
    with monkeypatch.context() as patch:
        patch.setattr(entry_control, "process_account_id", other_account)
        assert capture_owner_principal(attested_client).resolution == "unresolved"

    server = uvicorn.Server(
        uvicorn.Config(remote_server.build_app(srv_cfg), host="127.0.0.1", port=port, log_level="error")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 15
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.05)
    assert server.started
    state = tmp_path / "attested-remote"
    state.mkdir()
    (state / "token").write_text(token, encoding="utf-8")
    cfg_path = state / "client.json"
    cfg_path.write_text(
        json.dumps(
            dict(
                host="antigravity",
                url=f"http://127.0.0.1:{port}",
                token_file=str(state / "token"),
                state_dir=str(state),
            )
        ),
        encoding="utf-8",
    )
    try:
        remote_client.run_hook(
            remote_client.load_client_config(cfg_path),
            json.dumps(native(state, "我决定把回归演练端口固定为 19091。")).encode(),
            event="PreInvocation",
        )
        with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
            ev_id, extra_raw, scope_id = db.execute(
                "SELECT event_id, extra_json, scope_id FROM source_events WHERE entry_id='test-ag-1'"
            ).fetchone()
        extra = json.loads(extra_raw)
        assert extra["source_principal"]["resolution"] == "verified"
        assert extra["source_principal"]["principal_ref"].startswith("principal:hermes-human:v1:")

        with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity")) as local_hook:
            ctx = local_hook.context(local_hook.audience_of({"cwd": str(homes[0])}), "TEST-promote", "human_direct")
            proposal = draft(
                local_hook.core.source(ctx, ev_id, 1),
                "19091",
                subject="我",
                kind="decision",
                statement_kind="decision",
                predicate="回归演练端口",
            )
            envelope = dict(
                protocol_version="1.1",
                source_refs=[f"{ev_id}@1"],
                claim_proposals=[proposal],
                resume_proposals=[],
                reference_proposals=[],
            )
            accepted = local_hook.core.records.accept_claim_proposals(
                ctx, envelope, scope_id=scope_id, remaining_seconds=10
            ).items[0]
            assert accepted.state == "active"
        asyncio.run(_verify_remote_owner_mcp(cfg_path, accepted.ref))
    finally:
        server.should_exit = True
        thread.join(10)
        assert not thread.is_alive()

    assert remote_server.main(["attest-owner", "--home", str(homes[1]), "--host", "antigravity", "--off"]) == 0
    assert remote_server.load_server_config(homes[1], "antigravity").owner_attested is False


def test_record_reader_wait_budget_and_in_process_recall_timeout_no_double_pass(entries, monkeypatch):
    from scope_recall.adapters.clients import transcript

    _root, homes = entries
    waits: list[float] = []
    with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity")) as hook:
        real_capture = hook.capture

        def spy_capture(*args, **kwargs):
            waits.append(kwargs.get("wait", 1.0))
            return real_capture(*args, **kwargs)

        monkeypatch.setattr(hook, "capture", spy_capture)
        audience = hook.audience_of({"cwd": str(homes[0])})
        lines = remote_server.RecordLines(
            start=0,
            lines=[(128, transcript.Said("step-1", "assistant", "TEST long draft " * 200, NOW))],
        )
        hook.record_reader.read(
            "TEST-long-stop",
            audience,
            {},
            hook.clock.monotonic() + 8.0,
            remote=lines,
        )
        assert waits and waits[0] >= 4.0
        assert lines.through == 128

        own_calls = []
        monkeypatch.setattr(hook.prompt_recall, "own", lambda *a, **k: own_calls.append(1) or {"unexpected": True})

        class InProcessTimedOut:
            in_process = True

            def __call__(self, *_args, **_kwargs):
                return (
                    {},
                    {
                        "last_reason": "recall_incomplete",
                        "recall_error_detail": "deadline_exceeded_release_fence",
                        "recall_vectors": True,
                        "recall_vector_gap": None,
                        "recall_trace": None,
                    },
                )

        context = hook.context(audience, "TEST-in-process", "human_direct")
        out = hook.prompt_recall._answer_in_process(
            InProcessTimedOut(),
            {"hook_event_name": "UserPromptSubmit", "session_id": "TEST-in-process", "prompt": "TEST prompt"},
            4.0,
            (context, "TEST prompt", "req-1", (), hook.clock.monotonic() + 0.3, (), None, "TEST-in-process"),
        )
        assert out == {}
        assert own_calls == []
        assert hook.diagnostics.last_reason == "recall_incomplete"
        assert hook.resident_outcome == "failed:recall_incomplete:deadline_exceeded_release_fence"


def test_calibrated_remote_antigravity_preserves_in_context_dedup_and_aligns_clock(served, monkeypatch):
    """A calibrated remote Antigravity client with minor clock skew shifts prompt and in-context timestamps together."""
    from datetime import UTC, datetime, timedelta

    root, _homes, config = served
    server_now = datetime(2026, 11, 25, 20, 0, 0, tzinfo=UTC)
    client_skew = timedelta(seconds=3)
    monkeypatch.setattr(remote_server, "_now", lambda: server_now)

    t0_client = (server_now + client_skew).isoformat().replace("+00:00", "Z")
    t1_client = (server_now + client_skew + timedelta(seconds=5)).isoformat().replace("+00:00", "Z")
    monkeypatch.setattr(remote_client, "_now", lambda: t0_client)

    first = native(config["state_dir"], TEXT, index=0)
    path = Path(first["transcriptPath"])
    path.write_text(
        json.dumps(
            step(
                0,
                content=f"<USER_REQUEST>\n{TEXT}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>TEST host context",
                created_at=t0_client,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    remote_client.run_hook(config, json.dumps(first).encode(), event="PreInvocation")

    # Stored user prompt occurred_at is aligned to the server clock frame (t0_client - 3s == server_now).
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        stored_at = db.execute("SELECT occurred_at FROM source_events WHERE entry_id='test-ag-1'").fetchone()[0]
    assert datetime.fromisoformat(stored_at.replace("Z", "+00:00")) == server_now

    # Follow-up in the same uncompacted conversation keeps calibrated in_context_since and skips re-injecting step 0.
    monkeypatch.setattr(remote_client, "_now", lambda: t1_client)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                step(
                    1,
                    content="<USER_REQUEST>\nWhat is TEST atlas launch code?\n</USER_REQUEST>\n<ADDITIONAL_METADATA>x",
                    created_at=t1_client,
                )
            )
            + "\n"
        )
    second = dict(first, lastUserInput="What is TEST atlas launch code?", initialNumSteps=2)
    same_session_reply = remote_client.run_hook(config, json.dumps(second).encode(), event="PreInvocation")
    assert "BLUEBIRD-17" not in json.dumps(same_session_reply)

    # Another conversation on the same remote entry still recalls step 0 normally.
    other = native(config["state_dir"], "What is TEST atlas launch code?", index=0)
    other_path = Path(other["transcriptPath"])
    other_path.write_text(
        json.dumps(
            step(
                0,
                content="<USER_REQUEST>\nWhat is TEST atlas launch code?\n</USER_REQUEST>\n<ADDITIONAL_METADATA>x",
                created_at=t1_client,
            )
        )
        + "\n",
        encoding="utf-8",
    )
    cross_session_reply = remote_client.run_hook(config, json.dumps(other).encode(), event="PreInvocation")
    assert "BLUEBIRD-17" in json.dumps(cross_session_reply)


def test_private_rules_cache_skips_unchanged_writes_and_cleans_failed_temp(tmp_path, monkeypatch):
    """Unchanged private_rules responses perform zero replace writes, and failed replaces leave no .tmp files."""
    cfg = dict(state_dir=tmp_path / "state")
    replaces: list[Path] = []
    real_replace = os.replace

    def tracked_replace(src, dst):
        replaces.append(Path(src))
        return real_replace(src, dst)

    monkeypatch.setattr(remote_client.os, "replace", tracked_replace)
    remote_client._remember_private_rules(cfg, {"private_rules": False})
    assert len(replaces) == 1
    remote_client._remember_private_rules(cfg, {"private_rules": False})
    assert len(replaces) == 1, "identical cached boolean should not rewrite private-rules.json"

    def denied_replace(_src, _dst):
        raise PermissionError("simulated Windows sharing violation")

    monkeypatch.setattr(remote_client.os, "replace", denied_replace)
    monkeypatch.setattr(remote_client.time, "sleep", lambda _s: None)
    remote_client._remember_private_rules(cfg, {"private_rules": True})
    assert list(cfg["state_dir"].glob("*.tmp")) == []


def test_deferred_resident_recall_gives_warm_server_headroom_without_cold_attach_overrun(entries, monkeypatch):
    """Deferred CLI hooks wait up to the 0.5s lexical reserve before falling back and skip cold attach mid-flight."""
    _root, homes = entries
    attach_calls: list[int] = []
    monkeypatch.setattr(CodexHookHandler, "ensure_runtime", lambda self, *a, **k: attach_calls.append(1))

    raw = native(homes[0], text="Check deferred resident headroom.")
    with closing(CodexHookHandler.from_home(str(homes[0]), "antigravity", prompt_budget=1.6)) as hook:

        def warm_server(*_a, **_kw):
            # Exceeds (1.35s - 1.5s == 0s) old wait, fits comfortably inside (1.35s - 0.5s == 0.85s) deferred wait.
            time.sleep(0.25)
            return (
                {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "TEST-warm-kept"}},
                {"recall_vectors": True, "recall_vector_gap": None},
            )

        hook.resident_recall = warm_server
        out = hook.handle_payload(antigravity.normalize(raw, "PreInvocation"))
        assert "TEST-warm-kept" in json.dumps(antigravity.answer(out, "PreInvocation"))
        assert attach_calls == []


def test_remote_client_reads_dpapi_sealed_token_and_fails_open_on_unreadable_token(tmp_path, monkeypatch):
    """DPAPI-sealed token files round-trip with optional entropy on Windows and fail open as OSError otherwise."""
    import hashlib

    state_dir = tmp_path / "state"
    corrupt_path = tmp_path / "corrupt.bin"
    corrupt_path.write_bytes(b"\xff\xfe\x9d\x80")
    corrupt_cfg = {
        "host": "antigravity",
        "url": "http://127.0.0.1:9",
        "token_file": corrupt_path,
        "state_dir": state_dir,
    }
    assert remote_client._post(corrupt_cfg, {"payload": {"hook_event_name": "Stop"}}, 0.5) is None
    assert "no token to send (OSError)" in (state_dir / "remote-client.log").read_text(encoding="utf-8")

    if os.name != "nt":
        return

    monkeypatch.delenv("USERNAME", raising=False)
    cfg_path = tmp_path / "client.json"
    dpapi_file = tmp_path / "bearer.dpapi"
    cfg_path.write_text(
        json.dumps(
            {
                "host": "antigravity",
                "url": "http://127.0.0.1:9",
                "token_file": str(dpapi_file),
                "token_dpapi_entropy": "ScopeRecall/test-entry/v1",
                "state_dir": str(state_dir),
            }
        ),
        encoding="utf-8",
    )
    loaded = remote_client.load_client_config(cfg_path)
    assert loaded["token_dpapi_entropy"] == "ScopeRecall/test-entry/v1"
    digest = remote_client.make_token(loaded)
    sealed = dpapi_file.read_bytes()
    assert sealed.startswith(remote_client._DPAPI_PREFIX)
    unsealed = remote_client.read_token(loaded)
    assert hashlib.sha256(unsealed.encode("utf-8")).hexdigest() == digest

    wrong_entropy = {**loaded, "token_dpapi_entropy": "ScopeRecall/wrong-entry/v1"}
    assert remote_client._post(wrong_entropy, {"payload": {"hook_event_name": "PreInvocation"}}, 0.5) is None
