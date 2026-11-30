"""Remote hook transport regressions with synthetic client clocks and stores."""

import hashlib
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from scope_recall.adapters.clients import remote_server, transcript
from scope_recall.adapters.clients.boundary import IN_CONTEXT_FIELD
from scope_recall.adapters.clients.handler import CodexHookHandler, SystemHookClock
from scope_recall.adapters.clients.hook_events import HookEvents
from scope_recall.core import capture_inbox
from starlette.testclient import TestClient

from tests.host.codex.test_antigravity import entries
from tests.host.codex.test_remote import committed_prompt_capture


def _stamp(value):
    return value.isoformat().replace("+00:00", "Z")


@pytest.fixture
def timing_entry(entries):
    root, homes = entries
    token = "TEST-clock-" + uuid4().hex
    remote_server.write_server_config(
        homes[1],
        "antigravity",
        listen="127.0.0.1",
        port=18765,
        token_sha256=hashlib.sha256(token.encode()).hexdigest(),
    )
    return root, remote_server.load_server_config(homes[1], "antigravity"), token


def _http(config, token, **kwargs):
    return TestClient(remote_server.build_app(config, **kwargs), headers={"Authorization": f"Bearer {token}"})


def _post(client, payload, *, at, skew, outward_ms, record=None):
    """Send the same timestamps and calibration already available from installed clients."""
    sent = at + timedelta(milliseconds=5)
    observed = sent + skew
    body = dict(payload=payload, observed_at=_stamp(observed))
    if record is not None:
        body["record"] = record
    if outward_ms is not None:
        body["clock"] = {
            "client_at": _stamp(observed),
            "server_at": _stamp(sent + timedelta(milliseconds=outward_ms)),
            "received_at": _stamp(observed + timedelta(milliseconds=outward_ms + 40)),
        }
    response = client.post("/hook", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _send(client, *, session, turn, text, at, since, skew, outward_ms):
    payload = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": session,
        "turn_id": str(turn),
        "prompt": text,
        "cwd": "C:/TEST-transport",
        "occurred_at": _stamp(at + skew),
        IN_CONTEXT_FIELD: _stamp(since + skew),
    }
    return _post(client, payload, at=at, skew=skew, outward_ms=outward_ms)


@pytest.mark.parametrize(
    ("skew", "delays"),
    [
        (timedelta(0), (20, 150)),
        (timedelta(hours=3), (20, 150)),
        (timedelta(hours=-3), (20, 150)),
        (timedelta(0), (None, None)),
    ],
)
def test_native_boundary_filters_each_conversation_and_keeps_pre_checkpoint_history(
    timing_entry, committed_prompt_capture, skew, delays
):
    root, config, token = timing_entry
    opened = datetime.now(UTC) - timedelta(minutes=5)
    checkpoint = opened + timedelta(milliseconds=40)
    # A post-checkpoint message near enough to expose the calibration jitter.
    after = checkpoint + timedelta(milliseconds=60)
    session = str(uuid4())
    other = str(uuid4())
    early = "TEST atlas launch code is BLUEBIRD-17."
    late = "TEST atlas launch code is SPARROW-42."

    first_delay, later_delay = delays
    with _http(config, token) as client:
        answer = _send(
            client,
            session=session,
            turn=0,
            text=early,
            at=opened,
            since=opened,
            skew=skew,
            outward_ms=first_delay,
        )
        assert not answer["error"], answer
        said = transcript.Said("4", "assistant", late, _stamp(after + skew))
        record = {"start": 0, "lines": [[100, transcript.said_to_wire(said)]]}
        captured = _post(
            client,
            {"hook_event_name": "Stop", "session_id": session, "cwd": "C:/TEST-transport"},
            at=after,
            skew=skew,
            outward_ms=first_delay,
            record=record,
        )
        assert captured["through"] == 100, captured
        answer = _send(
            client,
            session=session,
            turn=5,
            text="What is TEST atlas launch code?",
            at=opened + timedelta(seconds=20),
            since=opened,
            skew=skew,
            outward_ms=later_delay,
        )
        assert "BLUEBIRD-17" not in str(answer["result"])

    with _http(config, token) as client:
        compacted = _send(
            client,
            session=session,
            turn=6,
            text="What is TEST atlas launch code?",
            at=opened + timedelta(seconds=30),
            since=checkpoint,
            skew=skew,
            outward_ms=later_delay,
        )
        assert "BLUEBIRD-17" in str(compacted["result"])
        assert "SPARROW-42" not in str(compacted["result"])
        separate = _send(
            client,
            session=other,
            turn=0,
            text="What is TEST atlas launch code?",
            at=opened + timedelta(seconds=31),
            since=opened + timedelta(seconds=31),
            skew=skew,
            outward_ms=later_delay,
        )
        assert "SPARROW-42" in str(separate["result"])
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        rows = dict(
            db.execute(
                "SELECT content, occurred_at FROM source_events WHERE content IN (?,?)", (early, late)
            ).fetchall()
        )
        assert len(rows) == 2
    for text, original in ((early, opened), (late, after)):
        recorded = datetime.fromisoformat(rows[text].replace("Z", "+00:00"))
        assert abs(recorded - original) < timedelta(seconds=1)


@pytest.mark.parametrize("legacy_queued", [False, True])
def test_rebuilt_server_suppresses_legacy_opening_and_replays_it_without_conflict(
    timing_entry, committed_prompt_capture, monkeypatch, legacy_queued
):
    root, config, token = timing_entry
    opened = datetime.now(UTC) - timedelta(minutes=5)
    session = str(uuid4())
    original = HookEvents._prompt_event
    early = "TEST atlas launch code is BLUEBIRD-17."

    def old_prompt_event(self, *args):
        event = original(self, *args)
        if event is not None:
            event.pop("native_occurred_at", None)
        return event

    args = dict(session=session, turn=0, text=early, at=opened, since=opened, skew=timedelta(seconds=3))
    with monkeypatch.context() as legacy, _http(config, token) as client:
        legacy.setattr(HookEvents, "_prompt_event", old_prompt_event)
        if legacy_queued:
            legacy.setattr(
                capture_inbox,
                "_commit",
                lambda _storage, _clock, _context, _token, prepared, *_args: capture_inbox._waiting(
                    prepared, "DEADLINE_EXCEEDED"
                ),
            )
        first = _send(client, **args, outward_ms=20)
        assert first["capture_durability"] == ("queued" if legacy_queued else "persisted"), first
    with _http(config, token) as client:
        replay = _send(client, **args, outward_ms=150)
        assert not replay["error"], replay
        answer = _send(
            client,
            session=session,
            turn=2,
            text="What is TEST atlas launch code?",
            at=opened + timedelta(seconds=15),
            since=opened,
            skew=timedelta(seconds=3),
            outward_ms=150,
        )
        assert "BLUEBIRD-17" not in str(answer["result"])
        compacted = _send(
            client,
            session=session,
            turn=3,
            text="What is TEST atlas launch code?",
            at=opened + timedelta(seconds=20),
            since=opened + timedelta(seconds=10),
            skew=timedelta(seconds=3),
            outward_ms=150,
        )
        assert "BLUEBIRD-17" in str(compacted["result"])
    with closing(sqlite3.connect(root / "memory.sqlite3")) as db:
        assert db.execute("SELECT count(*) FROM source_events WHERE content=?", (early,)).fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM capture_inbox").fetchone()[0] == 0


@pytest.mark.parametrize("custom_handler", [False, True])
def test_hook_body_processing_consumes_the_original_budget(timing_entry, monkeypatch, custom_handler):
    _root, config, token = timing_entry
    current = 100.0
    original = remote_server._hook_body
    remaining = []

    def decode(*args):
        nonlocal current
        current += 1.3
        return original(*args)

    def record_deadline(self, _event, _session, _audience, _payload, deadline):
        remaining.append(self.remaining(deadline))
        return {}

    monkeypatch.setattr(remote_server, "time", SimpleNamespace(monotonic=lambda: current))
    monkeypatch.setattr(SystemHookClock, "monotonic", lambda self: current)
    monkeypatch.setattr(remote_server, "_hook_body", decode)
    monkeypatch.setattr(CodexHookHandler, "_handle_start_or_prompt", record_deadline)
    monkeypatch.setattr(CodexHookHandler, "_hook_budget", lambda self: 2)
    with _http(config, token, hook_handler=remote_server.handle_request if custom_handler else None) as client:
        now = datetime.now(UTC)
        _send(
            client,
            session=str(uuid4()),
            turn=1,
            text="TEST request deadline",
            at=now,
            since=now,
            skew=timedelta(0),
            outward_ms=20,
        )
    assert remaining == [pytest.approx(0.7)]


def test_prompt_policy_reads_use_the_http_request_cutoff(timing_entry, committed_prompt_capture, monkeypatch):
    from scope_recall.core import MemoryCore
    from scope_recall.core.deadline import current_request_deadline

    _root, config, token = timing_entry
    now = datetime.now(UTC)
    session = str(uuid4())
    initial = dict(at=now - timedelta(seconds=5), since=now - timedelta(seconds=5), skew=timedelta(0), outward_ms=20)
    with _http(config, token) as client:
        first = _send(client, session=session, turn=1, text="TEST foreground palette is amber.", **initial)
        assert first["capture_durability"] == "persisted"
        original = MemoryCore.recall_packet_current
        cutoffs = []

        def read_current(self, *args, **kwargs):
            bound = current_request_deadline()
            cutoffs.append(None if bound is None else bound.deadline_monotonic)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(MemoryCore, "recall_packet_current", read_current)
        answer = _send(
            client,
            session=str(uuid4()),
            turn=2,
            text="What is TEST foreground palette?",
            at=now,
            since=now,
            skew=timedelta(0),
            outward_ms=20,
        )
    assert "amber" in str(answer["result"]), answer
    assert len(cutoffs) >= 2 and cutoffs[0] is not None
    assert max(cutoffs) - min(cutoffs) < 0.005


@pytest.mark.parametrize("phase", ["capture", "confirmation", "tail"])
def test_late_remote_prompt_keeps_capture_but_suppresses_injection(
    timing_entry, committed_prompt_capture, monkeypatch, phase
):
    from scope_recall.core import MemoryCore

    _root, config, token = timing_entry
    now = datetime.now(UTC)
    session = str(uuid4())
    initial = dict(at=now - timedelta(seconds=5), since=now - timedelta(seconds=5), skew=timedelta(0), outward_ms=20)
    with _http(config, token) as client:
        first = _send(client, session=session, turn=1, text="TEST cutoff palette is amber.", **initial)
        assert first["capture_durability"] == "persisted"
        tick = 100.0
        monkeypatch.setattr(remote_server, "time", SimpleNamespace(monotonic=lambda: tick))
        monkeypatch.setattr(SystemHookClock, "monotonic", lambda self: tick)
        monkeypatch.setattr(CodexHookHandler, "_hook_budget", lambda self: 2.0)
        owner, name = {
            "capture": (CodexHookHandler, "capture"),
            "confirmation": (MemoryCore, "confirm_session_brief"),
            "tail": (CodexHookHandler, "_finish_compaction"),
        }[phase]
        original = getattr(owner, name)

        def delayed(self, *args, **kwargs):
            nonlocal tick
            value = original(self, *args, **kwargs)
            tick = 102.0
            if phase == "tail":
                value = {**value, "systemMessage": "TEST ordinary hook notice."}
            return value

        monkeypatch.setattr(owner, name, delayed)
        answer = _send(
            client,
            session=str(uuid4()),
            turn=2,
            text="What is the TEST cutoff palette?",
            at=now,
            since=now,
            skew=timedelta(0),
            outward_ms=20,
        )
    assert answer["capture_durability"] == "persisted"
    assert not answer["retry"]
    assert answer["result"] == ({"systemMessage": "TEST ordinary hook notice."} if phase == "tail" else {})
    assert answer["injection"].get("injection_tokens", 0) == 0
    assert answer["injection"].get("delivery_reason") not in {"brief_delivered", "injection_delivered"}
