"""Forward authenticated host hooks and resume eligible queued captures.

The server checks each message against privacy rules at its original time. After a client learns that a store
has private intervals, it checks event metadata before saving or sending further captures. Existing captures
wait until the checks succeed.
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import itertools
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.parse
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scope_recall.core.file_lock import advisory_file_lock
from scope_recall.core.private import parse_recording_command

from ...host_registry import HOOK_TIMEOUTS as HOOK_TIMEOUTS
from ...host_registry import REMOTE_RECORD_HOSTS as _RECORD_HOSTS
from ...host_registry import REMOTE_SPOOL_HOSTS as _SPOOL_HOSTS
from ...host_registry import REMOTE_SPOOL_RECORD_HOSTS as _SPOOL_RECORD_HOSTS
from ...host_registry import remote_hook_wire
from ...runtime.remote_clock import _FRESH_RECORD_CLOCK_WINDOW_SECONDS, _fresh_clock_for, private_metadata
from ...runtime.remote_clock import event_times as _private_times
from ..host_profiles import HERMES_MAX_FACT_BYTES, HERMES_MAX_WIRE_BYTES
from . import hermes_privacy, hermes_queue, transcript
from .boundary import (
    EMPTY_ANSWER,
    is_workbuddy_agent_run,
)
from .hook_answer import command_block
from .remote_hook_input import RECORD_READ_BYTES as RECORD_READ_BYTES
from .remote_hook_input import (
    _ack_compaction,
    _error_reply,
    _hook_input,
    _normalize_hook_project,
    _pending_compaction,
    _record_part,
    _with_context_since,
)
from .remote_hook_input import _visible_payload as _visible_payload
from .remote_policy import _full_private_notice as _full_private_notice
from .remote_policy import _private_drop as _private_drop
from .remote_policy import _recall_only as _recall_only
from .remote_policy import direct_owner_command as direct_owner_command
from .remote_policy import eligible_body as eligible_body
from .remote_policy import owner_prompt as owner_prompt
from .remote_token import _CRYPTPROTECT_UI_FORBIDDEN as _CRYPTPROTECT_UI_FORBIDDEN
from .remote_token import _DPAPI_PREFIX as _DPAPI_PREFIX
from .remote_token import HOSTS as HOSTS
from .remote_token import RemoteClientError as RemoteClientError
from .remote_token import _dpapi_transform as _dpapi_transform
from .remote_token import _publish_token as _publish_token
from .remote_token import absolute_path as absolute_path
from .remote_token import load_client_config as load_client_config
from .remote_token import make_token as make_token
from .remote_token import read_token as read_token
from .session_marks import compaction_marker

#: The part of each wait the request may use; the interpreter's start and the answer take the rest.
_REQUEST_SHARE = 0.8

#: Hooks kept for later, oldest first; past this count or total byte ceiling the oldest is dropped.
SPOOL_LIMIT = 256
SPOOL_MAX_BYTES = 32 * 1024 * 1024
#: How long a flush of the spool may run, in its own process after a hook that got through.
FLUSH_SECONDS = 60.0
#: A connection to the server not open after this long is given up (over a tailnet relay one opens in about
#: a second), so a prompt is not held for the hook's whole wait while the server is away.
CONNECT_SECONDS = 3.0
#: After a connection could not be opened, hooks do not try for this long: a client whose server is away is
#: held up once in this time, not at every prompt.
AWAY_SECONDS = 60.0
#: The log of requests that did not get through is kept to about this size (one older copy is kept).
LOG_BYTES = 256 * 1024
_SPOOLED = frozenset({"UserPromptSubmit", "Stop", "SessionEnd", "Interrupt"})
_ACTIVE_SPOOL: ContextVar[Path | None] = ContextVar("scope_recall_active_spool", default=None)
_SPOOL_STATE: ContextVar[dict[str, Any] | None] = ContextVar("scope_recall_spool_state", default=None)
_ACTIVE_CONNECTION: ContextVar[tuple[Any, str, str] | None] = ContextVar("scope_recall_active_connection", default=None)


@contextmanager
def _bound_spool(spooled: Path | None):
    spool_token = _ACTIVE_SPOOL.set(spooled)
    try:
        yield
    finally:
        _ACTIVE_SPOOL.reset(spool_token)


@contextmanager
def _bound_spool_state(state: dict[str, Any]):
    token = _SPOOL_STATE.set(state)
    try:
        yield
    finally:
        _SPOOL_STATE.reset(token)


@contextmanager
def _bound_connection(connection: Any, token: str, url: str):
    ctx_token = _ACTIVE_CONNECTION.set((connection, token, url))
    try:
        yield
    finally:
        _ACTIVE_CONNECTION.reset(ctx_token)


#: The server refused the request itself (malformed, too large): sent again it is refused again, so it is
#: dropped and said in the log rather than kept at the head of the spool, where it would stop every later flush.
_REFUSED_FOR_GOOD = frozenset({400, 413})
_MAX_STDIN = 65536


def _now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _log(config: dict[str, Any], line: str) -> None:
    """One line in the state folder's log: a request that did not get through, or what the spool did."""
    path = config["state_dir"] / "remote-client.log"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_file() and path.stat().st_size > LOG_BYTES:
            os.replace(path, path.with_name(path.name + ".1"))
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{_now()} {line}\n")
    except OSError:
        pass


def _away_marker(config: dict[str, Any]) -> Path:
    return config["state_dir"] / "server-away"


def _server_away(config: dict[str, Any]) -> bool:
    """Whether a connection failed less than ``AWAY_SECONDS`` ago."""
    try:
        return time.time() - _away_marker(config).stat().st_mtime < AWAY_SECONDS
    except OSError:
        return False


def _connection_failed(config: dict[str, Any], event: object, exc: OSError) -> None:
    """Record the transport cooldown without retaining any hook content."""
    _log(config, f"{event}: no connection ({type(exc).__name__}); not trying for {AWAY_SECONDS:.0f} s")
    try:
        _away_marker(config).parent.mkdir(parents=True, exist_ok=True)
        _away_marker(config).write_text(_now(), encoding="utf-8")
    except OSError:
        pass


class HermesSizeError(ValueError):
    """A snapshot exceeds an encoded or decoded limit and cannot be retried unchanged."""


def _encoded_request(config: dict, body: dict, endpoint: str) -> tuple[bytes, dict]:
    raw = (
        hermes_queue.encode(body)
        if config["host"] == "hermes"
        else json.dumps(body, ensure_ascii=False).encode("utf-8")
    )
    headers = {}
    if config["host"] == "hermes" and endpoint == "/hook":
        if len(raw) > HERMES_MAX_FACT_BYTES:
            raise HermesSizeError("Hermes decoded envelope exceeds HTTP bound")
        if len(raw) > 512 * 1024:
            raw = gzip.compress(raw, mtime=0)
            headers["Content-Encoding"] = "gzip"
        if len(raw) > HERMES_MAX_WIRE_BYTES:
            raise HermesSizeError("Hermes encoded envelope exceeds HTTP bound")
    return raw, headers


def _refused_response(config: dict, event, status: int):
    _log(config, f"{event}: HTTP {status}, refused for good: not kept")
    return {"refused": status}


def _sync_filtered_body(target: dict[str, Any], filtered: dict[str, Any]) -> None:
    """Propagate privacy-scrubbed fields back onto the caller's body before any spool settle."""
    target["payload"] = filtered["payload"]
    if "record" in filtered:
        target["record"] = filtered["record"]
    if "clock" in filtered:
        target["clock"] = filtered["clock"]
    if "rule_marker" in filtered:
        target["rule_marker"] = filtered["rule_marker"]


def _scrub_spool_file(config: dict[str, Any], spooled: Path | None, body: dict[str, Any]) -> None:
    """Rewrite a retained spool file with the privacy-scrubbed body so private text never stays on disk."""
    if spooled is None or not spooled.exists():
        return
    include_record = config["host"] in _SPOOL_RECORD_HOSTS and body.get("record") is not None
    if include_record:
        _stamp_record_clocks(body)
    entry: dict[str, Any] = {
        "payload": body["payload"],
        "observed_at": body.get("observed_at"),
        "clock": body.get("clock"),
    }
    if include_record:
        entry["record"] = body["record"]
    _rewrite_spool(spooled, entry)


def _retain_or_drop_spool(
    config: dict[str, Any], spooled: Path | None, body: dict[str, Any], state: dict[str, Any]
) -> None:
    """Drop empty-shell spools for hosts without spooled records, or rewrite retained spools with scrubbed content."""
    if spooled is None:
        return
    if config["host"] not in _SPOOL_RECORD_HOSTS and state.get("record_only_scrubbed"):
        spooled.unlink(missing_ok=True)
    elif state.get("record_only_scrubbed") or state.get("private_rules"):
        _scrub_spool_file(config, spooled, body)


def _checked_hook_body(config, body, event, *, deadline, spooled):
    """Check the connected request before sending any eligible hook content.

    The cache only decides whether to stage locally. A live verdict is required
    on the connected path, including when no previous hook saw a private rule.
    """
    host = config["host"]
    if host == "hermes":
        return body, None
    if direct_owner_command(body, host):
        return body, None
    state = _private_check(config, body, deadline - time.monotonic())
    if state is None:
        # Keep any spooled copy intact on transient privacy-check failure so a later flush can verify and deliver it.
        _log(config, f"{event}: private state unverified, not sent")
        return None, None
    historical = spooled is not None and body.get("fresh_observation") is not True
    filtered, state = eligible_body(body, state, host, historical=historical)
    _sync_filtered_body(body, filtered)
    if state.get("mode") == "full" and not (state["capture_blocked"] or state["recall_blocked"]):
        _retain_or_drop_spool(config, spooled, body, state)
        _log(config, f"{event}: deferred pre-private hook while full private mode is active")
        return None, None
    blocked = _private_drop(state, event)
    if (blocked or state["capture_blocked"]) and spooled is not None:
        spooled.unlink(missing_ok=True)
    if blocked:
        _log(config, f"{event}: private mode {state.get('mode')}, not sent")
        return None, _full_private_notice(state, event)
    if historical and state["capture_blocked"]:
        _log(config, f"{event}: dropped historical spooled hook under read-only private mode")
        return None, None
    _retain_or_drop_spool(config, spooled, body, state)
    return _recall_only(filtered, host) if state["capture_blocked"] else filtered, None


def _remaining_transport_time(deadline: float) -> float:
    """Apply one deadline to connecting, checking privacy and sending the body."""
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("remote request budget exhausted")
    return left


def _set_socket_timeout(connection: Any, deadline: float) -> None:
    """Update the underlying socket timeout when the HTTP connection exposes a live socket."""
    timeout = _remaining_transport_time(deadline)
    sock = getattr(connection, "sock", None)
    if sock is not None:
        sock.settimeout(timeout)


def _post(
    config: dict[str, Any],
    body: dict[str, Any],
    timeout: float,
    *,
    endpoint: str = "/hook",
    spooled: Path | None = None,
) -> dict[str, Any] | None:
    """The server's answer, or None when it could not be reached in time or refused.

    The connection is opened to the server itself, never through a proxy: HTTP_PROXY and the system proxy
    are for the internet, and one on 127.0.0.1 would take the request away from the private network.
    """
    until = time.monotonic() + timeout
    event = "mcp" if endpoint == "/mcp" else (body.get("payload") or {}).get("hook_event_name")
    try:
        token = read_token(config)
    except OSError as exc:
        _log(config, f"{event}: no token to send ({type(exc).__name__})")
        return None
    url = urllib.parse.urlsplit(config["url"])
    kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    connection = None
    try:
        connection = kind(url.hostname, url.port, timeout=min(CONNECT_SECONDS, _remaining_transport_time(until)))
        try:
            connection.connect()
        except OSError as exc:
            _connection_failed(config, event, exc)
            return None
        if endpoint == "/hook":
            with _bound_connection(connection, token, config["url"]):
                checked_body, notice = _checked_hook_body(
                    config, body, event, deadline=until, spooled=spooled or _ACTIVE_SPOOL.get()
                )
            if checked_body is None:
                return notice
            body = checked_body
        encoded, encoding_headers = _encoded_request(config, body, endpoint)
        if hasattr(connection, "sock") and connection.sock is None:
            connection.timeout = min(CONNECT_SECONDS, _remaining_transport_time(until))
            connection.connect()
        _set_socket_timeout(connection, until)
        connection.request(
            "POST",
            f"{url.path}{endpoint}",
            body=encoded,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
                "Accept": "application/json, text/event-stream",
                **encoding_headers,
            },
        )
        _set_socket_timeout(connection, until)
        response = connection.getresponse()
        raw = response.read()
        if response.status in _REFUSED_FOR_GOOD:
            return _refused_response(config, event, response.status)
        if response.status != 200:
            # Streamable HTTP acknowledges notifications with an empty 202 response.
            acknowledged = endpoint == "/mcp" and "id" not in body and response.status == 202 and not raw
            if not acknowledged:
                _log(config, f"{event}: HTTP {response.status}")
            return None
        decoded = raw.decode("utf-8")
        data = [line[5:].strip() for line in decoded.splitlines() if line.startswith("data:")]
        answer = json.loads(data[-1] if data else decoded)
    except HermesSizeError:
        _log(config, f"{event}: Hermes envelope cannot fit HTTP bounds")
        answer = {"refused": 413}
    except (OSError, http.client.HTTPException, ValueError) as exc:
        _log(config, f"{event}: no answer in {timeout:.1f} s ({type(exc).__name__})")
        return None
    finally:
        if connection is not None:
            connection.close()
    try:
        _away_marker(config).unlink(missing_ok=True)
    except OSError:
        pass
    if isinstance(answer, dict):
        _remember_private_rules(config, answer)
    return answer if isinstance(answer, dict) else None


def _hermes_checked(config: dict, payload: dict, seconds: float) -> dict | None:
    """Verify original event and row times before any content request, including reads and MCP."""
    until = time.monotonic() + seconds
    combined: dict[str, Any] = {"decisions": [False] * len(payload.get("events", [])), "history_decisions": {}}
    try:
        for body in hermes_privacy.batches(payload, 65536):
            if time.monotonic() >= until:
                return None
            answer = _post(config, body, until - time.monotonic(), endpoint="/private/check")
            if answer is None:
                return None
            if answer.get("refused") == 413:
                return {**payload, "_oversized": True}
            if answer.get("terminal"):
                return hermes_privacy.eligible(payload, answer)
            if not isinstance(answer.get("decisions"), list) or not isinstance(answer.get("history_decisions"), dict):
                return None
            combined["decisions"] = [a or b for a, b in zip(combined["decisions"], answer["decisions"], strict=True)]
            for key, decisions in answer["history_decisions"].items():
                combined["history_decisions"].setdefault(key, []).extend(decisions)
            combined["recall_blocked"] = combined.get("recall_blocked", False) or answer.get("recall_blocked", False)
        return hermes_privacy.eligible(payload, combined)
    except hermes_privacy.MetadataTooLarge:
        return {**payload, "_oversized": True}


def _send_hermes_item(config: dict, item: Path, until: float) -> tuple[int | None, dict]:
    """Settle one head snapshot; never transmit content after an unsuccessful metadata check."""
    try:
        kept = json.loads(item.read_text(encoding="utf-8"))
        if not isinstance(kept, dict) or not isinstance(kept.get("payload"), dict):
            raise ValueError("malformed_hermes_spool")
        payload = kept["payload"]
    except (ValueError, KeyError, TypeError) as exc:
        _log(config, f"Hermes queue: dropped unreadable head spool ({type(exc).__name__})")
        item.unlink(missing_ok=True)
        return 0, {"terminal": True, "retry": False}
    checked = _hermes_checked(config, payload, min(5.0, max(0.2, until - time.monotonic())))
    if checked is None:
        return None, {}
    if checked.get("_oversized"):
        hermes_queue.discard(config, item, payload, _now())
        return 0, {"terminal": True, "retry": False}
    if checked.get("_refused"):
        hermes_queue.acknowledge(config, item, payload)
        return 0, {"terminal": True, "retry": False}
    if time.monotonic() >= until:
        return None, {}
    answer = _post(config, {**kept, "payload": checked}, min(30.0, until - time.monotonic()))
    if answer is None or answer.get("retry"):
        return None, answer or {}
    if answer.get("refused") in _REFUSED_FOR_GOOD:
        hermes_queue.discard(config, item, payload, _now())
        return 0, {"terminal": True, "retry": False}
    hermes_queue.acknowledge(config, item, payload)
    return 1, {**answer, "delivered_revision": payload.get("revision")}


def _drain_hermes(config: dict, until: float, target: str | None = None) -> tuple[int, dict]:
    """Drain under the common send mutex; a claimed head stops this sender rather than being overtaken."""
    sent, result = 0, {}
    while time.monotonic() < until - 0.2:
        items = sorted(_spool_dir(config).glob("*.json"))
        if not items:
            break
        item = items[0]
        try:
            with advisory_file_lock(item.with_suffix(".claim"), timeout_seconds=0):
                outcome, answer = _send_hermes_item(config, item, until)
        except TimeoutError:
            break
        except (OSError, ValueError) as exc:
            _log(config, f"Hermes queue: {type(exc).__name__}; head retained")
            break
        _remove_settled_claim(item)
        if outcome is None:
            break
        sent += outcome
        if target is not None and item.name.endswith(f"-{target}.json"):
            result = answer
            break
    return sent, result


def _flush_hermes(config: dict, seconds: float) -> int:
    try:
        with hermes_queue.sending(config):
            return _drain_hermes(config, time.monotonic() + seconds)[0]
    except TimeoutError:
        return 0


def hermes_hook(config: dict[str, Any], payload: dict, *, keep: bool = True) -> dict:
    """Coalesce one turn, then serialize transmissions from the shared Hermes queue."""
    until = time.monotonic() + 7.0
    probe_timeout = 1.5 if _server_away(config) and _private_rules(config) else min(5.0, until - time.monotonic())
    checked = (
        None
        if (_server_away(config) and not _private_rules(config))
        else _hermes_checked(config, payload, min(probe_timeout, max(0.2, until - time.monotonic())))
    )
    if checked is not None and (checked.get("_oversized") or checked.get("_refused")):
        if keep and checked.get("_oversized"):
            hermes_queue.discard(config, None, payload, _now())
        return {"terminal": True, "retry": False}
    if checked is None and _private_rules(config):
        return {}
    if keep:
        try:
            hermes_queue.put(config, checked or payload, _now())
        except (OSError, TimeoutError, ValueError) as exc:
            _log(config, f"Hermes queue: could not retain ({type(exc).__name__})")
            return {}
    if checked is None:
        return {}
    try:
        with hermes_queue.sending(config):
            _sent, answer = _drain_hermes(config, until, payload.get("queue_key") if keep else None)
            if keep:
                return answer
            if any(_spool_dir(config).glob("*.json")) or time.monotonic() >= until:
                return {}
            return _post(config, {"payload": checked}, until - time.monotonic()) or {}
    except TimeoutError:
        return {}


def hermes_tool(config: dict[str, Any], name: str, arguments: dict, meta: dict) -> str | None:
    """Preflight read privacy with content-free metadata before sending a tool's filtered arguments."""
    if _server_away(config):
        return None
    payload = meta.get("scope-recall/hermes")
    if not isinstance(payload, dict):
        return '{"error":"ACCESS_DENIED"}'
    checked = _hermes_checked(config, {**payload, "tool_read": True}, 1.0) if isinstance(payload, dict) else None
    if checked is None or checked.get("_refused") or checked.get("_oversized"):
        return None
    try:
        with hermes_queue.sending(config):
            answer = _post(
                config,
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments, "_meta": meta},
                },
                6.0,
                endpoint="/mcp",
            )
    except TimeoutError:
        return None
    result = (answer or {}).get("result", {})
    return next((row["text"] for row in result.get("content", []) if row.get("type") == "text"), None)


# -- private state before anything is sent -----------------------------------


def _cached_private_rules(config: dict[str, Any]) -> bool | None:
    """Read the cached server private-rule presence boolean, or None when absent or unreadable."""
    try:
        answer = json.loads((config["state_dir"] / "private-rules.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    value = answer.get("private_rules") if isinstance(answer, dict) else None
    return value if type(value) is bool else None


def _private_rules(config: dict[str, Any]) -> bool:
    """Use ordinary offline queues until the server reports private history."""
    return _cached_private_rules(config) is True


def _remember_private_rules(config: dict[str, Any], answer: dict[str, Any]) -> None:
    """Atomically retain only a changed boolean; readers must never see a partial file or leaked temp file."""
    value = answer.get("private_rules")
    if type(value) is not bool or _cached_private_rules(config) == value:
        return
    folder = config["state_dir"]
    pending = folder / f"private-rules.{os.getpid()}.{time.time_ns()}.tmp"
    target = folder / "private-rules.json"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        pending.write_text(json.dumps({"private_rules": value}), encoding="utf-8", newline="\n")
        for attempt in range(2):
            try:
                os.replace(pending, target)
                break
            except PermissionError:
                if attempt == 1:
                    raise
                time.sleep(0.01)
    except OSError as exc:
        _log(config, f"private rule metadata not kept ({type(exc).__name__})")
    finally:
        try:
            pending.unlink(missing_ok=True)
        except OSError:
            pass


def _private_check(config: dict[str, Any], body: dict[str, Any], timeout: float) -> dict[str, Any] | None:
    """Check all record instants in bounded metadata requests before sending any content."""
    if timeout <= 0:
        return None
    until = time.monotonic() + timeout
    times = _private_times(body, body.get("observed_at"), config.get("host"))
    moments: list[Any] = list(times) if times else [None]
    fresh = body.get("fresh_observation") is True or body["payload"].get("fresh_observation") is True
    has_record = body["payload"].get("hook_event_name") != "UserPromptSubmit" and (
        body.get("record") is not None
        or (config.get("host") == "dsh" and isinstance(body["payload"].get("record"), list))
    )
    if fresh and not isinstance(body.get("clock"), dict):
        calibration = _private_batch(config, body, [], until - time.monotonic())
        if calibration is None:
            return None
        body["clock"] = calibration.get("clock")
        if type(calibration.get("rule_marker")) is int:
            body.setdefault("rule_marker", calibration["rule_marker"])
        if calibration.get("recall_blocked") and not has_record:
            return calibration
    state = None
    decisions = {}
    full_decisions = {}
    for start in range(0, len(moments), 64):
        left = until - time.monotonic()
        if left <= 0:
            return None
        batch = moments[start : start + 64]
        answer = _private_batch(config, body, batch, left)
        if answer is None:
            return None
        if type(answer.get("rule_marker")) is int and "rule_marker" not in body:
            body["rule_marker"] = answer["rule_marker"]
        verdicts = answer.get("decisions")
        if isinstance(verdicts, list) and len(verdicts) == len(batch):
            decisions.update(zip(batch, verdicts, strict=True))
        full = answer.get("full_decisions")
        if not isinstance(full, list) or len(full) != len(batch):
            full = [answer["capture_blocked"]] * len(batch)
        full_decisions.update(zip(batch, full, strict=True))
        if state is None:
            state = dict(answer)
        else:
            state["capture_blocked"] |= answer["capture_blocked"]
            state["recall_blocked"] |= answer["recall_blocked"]
        if type(answer.get("private_rules")) is bool:
            state["private_rules"] = answer["private_rules"]
    if state is not None:
        state["event_decisions"] = decisions
        state["full_event_decisions"] = full_decisions
        state["clocks"] = private_metadata(body, moments, host=config.get("host"))["clocks"]
    return state


def _send_private_batch(
    connection: Any, path: str, encoded: bytes, token: str, until: float, *, borrowed: bool
) -> tuple[int, bytes]:
    """Post one /private/check batch, reconnecting once if a borrowed Keep-Alive socket closed."""
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
    for attempt in range(2 if borrowed else 1):
        try:
            if hasattr(connection, "sock") and connection.sock is None:
                connection.timeout = _remaining_transport_time(until)
                connection.connect()
            _set_socket_timeout(connection, until)
            connection.request("POST", path, body=encoded, headers=headers)
            _set_socket_timeout(connection, until)
            response = connection.getresponse()
            return response.status, response.read()
        except (OSError, http.client.HTTPException):
            if not borrowed or attempt == 1:
                raise
            connection.close()
    raise http.client.HTTPException("unreachable")


def _private_batch(
    config: dict[str, Any], body: dict[str, Any], times: list[Any], timeout: float
) -> dict[str, Any] | None:
    """Ask the entry's server whether this request or a recall is private, before sending any content.

    Only a session id, a project path and event instants travel here.  A missing
    answer means the state could not be verified: the caller must not send the
    hook's content.
    """
    until = time.monotonic() + min(3.0, max(1.0, timeout * 0.4), timeout)
    payload = body.get("payload")
    if not isinstance(payload, dict):
        return None
    session = payload.get("session_id")
    if type(session) is not str or not session.strip():
        return None
    request = {
        **private_metadata(body, times, host=config.get("host")),
        "sent_at": body.get("observed_at") or payload.get("calibration_started_at") or _now(),
    }
    shared = _ACTIVE_CONNECTION.get()
    borrowed = False
    connection: http.client.HTTPConnection | None = None
    if shared is not None and shared[2] == config["url"]:
        borrowed = True
        connection, token = shared[0], shared[1]
    else:
        try:
            token = read_token(config)
        except OSError as exc:
            _log(config, f"{payload.get('hook_event_name')}: no token to send ({type(exc).__name__})")
            return None
    url = urllib.parse.urlsplit(config["url"])
    kind = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    try:
        if connection is None:
            connection = kind(url.hostname, url.port, timeout=_remaining_transport_time(until))
            try:
                connection.connect()
            except OSError as exc:
                _connection_failed(config, payload.get("hook_event_name"), exc)
                return None
        encoded = json.dumps(request, ensure_ascii=False).encode("utf-8")
        status, raw = _send_private_batch(
            connection, f"{url.path}/private/check", encoded, token, until, borrowed=borrowed
        )
        if status != 200:
            _log(config, f"{payload.get('hook_event_name')}: HTTP {status}; private state unverified")
            return None
        answer = json.loads(raw.decode("utf-8"))
        if isinstance(answer, dict) and isinstance(answer.get("clock"), dict) and "received_at" not in answer["clock"]:
            answer["clock"]["received_at"] = _now()
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        if not borrowed and connection is not None:
            connection.close()
    if (
        not isinstance(answer, dict)
        or type(answer.get("capture_blocked")) is not bool
        or type(answer.get("recall_blocked")) is not bool
    ):
        return None
    try:
        _away_marker(config).unlink(missing_ok=True)
    except OSError:
        pass
    _remember_private_rules(config, answer)
    return answer


# -- the spool (offline hook queue) ------------------------------------------


def _spool_dir(config: dict[str, Any]) -> Path:
    return config["state_dir"] / "spool"


_SPOOL_SEQUENCE = itertools.count()


def _spool(
    config: dict[str, Any],
    payload: dict[str, Any],
    observed_at: str,
    *,
    clock=None,
    claims=None,
    record: dict[str, Any] | None = None,
) -> Path | None:
    folder = _spool_dir(config)
    entry: dict[str, Any] = {"payload": payload, "observed_at": observed_at, "clock": clock}
    if record is not None:
        entry["record"] = record
    encoded = json.dumps(entry, ensure_ascii=False).encode("utf-8")
    if len(encoded) > SPOOL_MAX_BYTES:
        _log(config, f"spool skipped: entry exceeds {SPOOL_MAX_BYTES} bytes")
        return None
    try:
        folder.mkdir(parents=True, exist_ok=True)
        sizes: list[tuple[Path, int]] = []
        remaining_bytes = 0
        for existing in sorted(folder.glob("*.json")):
            try:
                size = existing.stat().st_size
            except OSError:
                size = 0
            sizes.append((existing, size))
            remaining_bytes += size
        drop_count = 0
        while drop_count < len(sizes) and (
            len(sizes) - drop_count >= SPOOL_LIMIT or remaining_bytes + len(encoded) > SPOOL_MAX_BYTES
        ):
            remaining_bytes -= sizes[drop_count][1]
            drop_count += 1
        dropped = [stale for stale, _size in sizes[:drop_count]]
        for stale in dropped:
            stale.unlink(missing_ok=True)
            _remove_settled_claim(stale)
        if dropped:
            _log(config, f"spool full: dropped the {len(dropped)} oldest")
        # The clock can read the same twice in a row, and a name taken twice would replace the hook kept under it.
        name = f"{time.time_ns():020d}-{os.getpid()}-{next(_SPOOL_SEQUENCE):06d}.json"
        pending = folder / f"{name}.tmp"
        try:
            pending.write_bytes(encoded)
            if claims is not None:
                claims.callback(_remove_settled_claim, folder / name)
                claims.enter_context(advisory_file_lock((folder / name).with_suffix(".claim"), timeout_seconds=0))
            os.replace(pending, folder / name)
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
        return folder / name
    except (OSError, TimeoutError):
        return None


def _rewrite_spool(item: Path, entry: dict[str, Any]) -> bool:
    """Atomically replace a claimed spool file with an updated entry (e.g. trimmed unacknowledged tail)."""
    pending = item.with_name(f"{item.name}.tmp")
    try:
        pending.write_bytes(json.dumps(entry, ensure_ascii=False).encode("utf-8"))
        os.replace(pending, item)
        return True
    except OSError:
        pending.unlink(missing_ok=True)
        return False


def _unacknowledged_record(record: dict[str, Any] | None, answer: dict[str, Any]) -> dict[str, Any] | None:
    """Return the unacknowledged tail of a spooled record, or None when every line is settled."""
    if not isinstance(record, dict) or answer.get("refused") or "through" not in answer:
        return None
    if answer.get("error") == "ACCESS_DENIED" or answer.get("reason") in {
        "no_audience",
        "invalid_session",
        "agent_run",
        "not_recorded",
    }:
        return None
    gaps = answer.get("capture_gaps")
    if isinstance(gaps, list) and any(gap in {"entry_state:paused", "entry_state:read-only"} for gap in gaps):
        return None
    lines = record.get("lines")
    if not isinstance(lines, list) or not lines:
        return None
    through = answer.get("through")
    if type(through) is int:
        remaining = [
            pair
            for pair in lines
            if isinstance(pair, list) and len(pair) == 2 and type(pair[0]) is int and pair[0] > through
        ]
        if not any(said is not None for _end, said in remaining):
            return None
        return {"start": through, "lines": remaining}
    if through is None and any(isinstance(pair, list) and len(pair) == 2 and pair[1] is not None for pair in lines):
        return record
    return None


def _settle_spool(
    config: dict[str, Any],
    spooled: Path | None,
    body: dict[str, Any],
    answer: dict[str, Any] | None,
) -> None:
    """Drop fully acknowledged spool files, trim partial record tails, and report durable staging."""
    if spooled is None:
        return
    include_record = config["host"] in _SPOOL_RECORD_HOSTS and body.get("record") is not None
    rewritten = False
    if answer is not None:
        if answer.get("refused"):
            spooled.unlink(missing_ok=True)
        else:
            if include_record:
                _stamp_record_clocks(body)
            remaining = _unacknowledged_record(body.get("record"), answer) if include_record else None
            if remaining is not None:
                rewritten = _rewrite_spool(
                    spooled,
                    {
                        "payload": body["payload"],
                        "observed_at": body["observed_at"],
                        "clock": body.get("clock"),
                        "record": remaining,
                    },
                )
            elif not answer.get("retry"):
                spooled.unlink(missing_ok=True)
    # Persist calibrated clock (and per-line record clocks) if foreground /hook failed or deferred after /private/check.
    if not rewritten and spooled.exists() and isinstance(body.get("clock"), dict):
        if include_record:
            _stamp_record_clocks(body)
        entry: dict[str, Any] = {
            "payload": body["payload"],
            "observed_at": body["observed_at"],
            "clock": body.get("clock"),
        }
        if include_record:
            entry["record"] = body["record"]
        _rewrite_spool(spooled, entry)
    spool_state = _SPOOL_STATE.get()
    if spool_state is not None and include_record and spooled.exists():
        spool_state["record_kept"] = True


def flush_spool(config: dict[str, Any], seconds: float = FLUSH_SECONDS) -> int:
    """Send what earlier hooks could not, oldest first, within ``seconds``; stop at the first failure.

    One flusher at a time (a lock file beside the spool).  Returns how many were sent.
    """
    if config["host"] == "hermes":
        return _flush_hermes(config, seconds)
    folder = _spool_dir(config)
    if not folder.is_dir():
        return 0
    lock = folder / "flush.lock"
    sent = 0
    until = time.monotonic() + seconds
    try:
        with advisory_file_lock(lock, timeout_seconds=0):
            for item in sorted(folder.glob("*.json")):
                left = until - time.monotonic()
                if left < 1.0:
                    break
                try:
                    with advisory_file_lock(item.with_suffix(".claim"), timeout_seconds=0):
                        outcome = _flush_item(config, item, left)
                except TimeoutError:
                    continue
                _remove_settled_claim(item)
                if outcome is None:
                    break
                sent += outcome
    except (OSError, TimeoutError):
        return 0
    left = sum(1 for _item in folder.glob("*.json"))
    _log(config, f"flush: sent {sent}, {left} still kept")
    return sent


def _remove_settled_claim(item: Path) -> None:
    """Remove an unlocked sidecar only after its uniquely named payload has gone."""
    try:
        if not item.exists():
            item.with_suffix(".claim").unlink(missing_ok=True)
    except OSError:
        # Another sender may still have opened this settled sidecar on Windows.
        # Its cleanup cannot turn a delivered hook into a failed request.
        pass


def _flush_record_pending(config: dict[str, Any], item: Path, kept: dict[str, Any], answer: dict[str, Any]) -> bool:
    """Trim confirmed prefix of a spooled record; return True when unacknowledged lines still remain."""
    if config["host"] not in _SPOOL_RECORD_HOSTS or answer.get("refused"):
        return False
    remaining = _unacknowledged_record(kept.get("record"), answer)
    if remaining is None:
        return False
    if remaining != kept.get("record"):
        _rewrite_spool(item, {**kept, "record": remaining})
    return True


def _save_record_cursor(
    cursor: transcript.Cursor | None,
    record_page: transcript.RecordPage | None,
    body: dict[str, Any],
    answer: dict[str, Any] | None,
    spool_state: dict[str, Any],
) -> None:
    """Advance the local transcript cursor to the durably staged or server-confirmed byte offset."""
    record = body.get("record")
    if cursor is None or not isinstance(record, dict):
        return
    target = (
        record["lines"][-1][0]
        if spool_state.get("record_kept")
        else (answer.get("through") if isinstance(answer, dict) and not answer.get("refused") else None)
    )
    if type(target) is int and target > record["start"]:
        cursor.save(target, directory=record_page.directory_at(target) if record_page is not None else None)


def _flush_item(config, item: Path, left: float) -> int | None:
    """Send one claimed item; None stops this pass, zero skips it, one counts delivery."""
    if not item.exists():
        return 0
    try:
        kept = json.loads(item.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        _log(config, f"flush: dropped an unreadable spool file ({type(exc).__name__})")
        item.unlink(missing_ok=True)
        return 0
    payload = kept.get("payload")
    session = payload.get("session_id") if isinstance(payload, dict) else None
    session = session if type(session) is str else None
    compact = compaction_marker(config, session) if session is not None else None
    if compact is not None:
        kept.update(compacted_at=compact["at"], compaction_seq=compact["ordinal"], compaction_epoch=compact["epoch"])
    require_private_check = config["host"] != "hermes" and _private_rules(config)
    if require_private_check:
        state = _private_check(config, kept, min(left, 10.0))
        if state is None:
            return None
        kept, state = eligible_body(kept, state, config["host"], historical=True)
        if state["capture_blocked"] or state["recall_blocked"]:
            item.unlink(missing_ok=True)
            _log(config, f"flush: dropped one kept hook under private mode {state.get('mode')}")
            return 0
        if state.get("mode") == "full":
            _log(config, "flush: deferred pre-private kept hook while full private mode is active")
            return None
    with _bound_spool(item):
        answer = _post(config, kept, min(left, 30.0))
    if not item.exists():
        return 0
    if answer is None or _flush_record_pending(config, item, kept, answer) or answer.get("retry"):
        return None
    _ack_compaction(config, session, compact, answer)
    item.unlink(missing_ok=True)
    return int(not answer.get("refused"))


def _start_flush(config: dict[str, Any]) -> None:
    """Flush the spool in a process of its own, so the hook itself answers inside its short wait.

    On Windows with a console of its own that has no window, not detached: the interpreter is often a launcher
    that starts python.exe as its child, and a console program started by a process without a console gets a
    new console, which Windows Terminal shows as a window on the desktop.
    """
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    try:
        subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-B",
                "-m",
                "scope_recall.adapters.codex.remote_client",
                "flush",
                "--config",
                str(config["config"]),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=flags,
            start_new_session=os.name != "nt",
        )
    except OSError:
        pass


# -- the hook ----------------------------------------------------------------


def run_hook(
    config: dict[str, Any], raw: bytes, *, started: float | None = None, event: str | None = None
) -> dict[str, Any]:
    started = time.monotonic() if started is None else started
    payload, local, original = _hook_input(raw, host=config.get("host"), event=event)
    if payload is None:
        return local
    event = payload.get("hook_event_name")
    _normalize_hook_project(payload)
    host = config["host"]
    if event == "PrivateCheck":
        return _private_check(config, {"payload": payload}, 2.0) or {}
    wait = HOOK_TIMEOUTS[host].get(event)
    if wait is None:
        return {}
    until = started + wait * _REQUEST_SHARE
    # Every request carries the moment the hook ran here.  A request that timed out here may still have been
    # stored there, and its replay must then be the same event, not a second one with a later time.
    observed_at = _now()
    direct_command = bool(original and owner_prompt(host, original) and parse_recording_command(original.get("prompt")))
    session, compact = (None, None) if direct_command else _pending_compaction(config, payload, observed_at)
    if host in {"claude-code", "minimax-code"} and event == "UserPromptSubmit":
        payload = _with_context_since(payload, host=host)
    body: dict[str, Any] = {"payload": payload, "observed_at": observed_at, "fresh_observation": True}
    if direct_command:
        body = {
            "payload": payload,
            "observed_at": observed_at,
            "fresh_observation": True,
            "direct_owner_command": True,
            "command_id": secrets.token_hex(16),
        }
    if compact is not None:
        body.update(compacted_at=compact["at"], compaction_seq=compact["ordinal"], compaction_epoch=compact["epoch"])
    cursor = None
    record_page = None
    if (
        host in _RECORD_HOSTS
        and event in ("Stop", "SessionEnd")
        and not (host == "workbuddy" and is_workbuddy_agent_run(payload))
    ):
        part = _record_part(config, payload)
        if part is not None:
            body["record"], cursor, record_page = part
        if host == "workbuddy" and event == "Stop" and _error_reply(payload):
            # The record is here, not on the server: this side says whether the reply is an error WorkBuddy showed.
            body["error_reply"] = True

    if remote_hook_wire(host) == "antigravity":
        from .antigravity import scrub_remote

        scrub_remote(body)
    spool_state: dict[str, Any] = {}
    if direct_command:
        answer = _post(config, body, until - time.monotonic())
    else:
        with _bound_spool_state(spool_state):
            answer = _send_checked(config, body, until)
    _save_record_cursor(cursor, record_page, body, answer, spool_state)
    if answer is None or answer.get("refused"):
        return command_block(host, "Scope Recall could not change recording mode.") if direct_command else {}
    _ack_compaction(config, session, compact, answer)
    if host in _SPOOL_HOSTS and any(_spool_dir(config).glob("*.json")):
        _start_flush(config)
    result = answer.get("result")
    return result if isinstance(result, dict) else {}


def _send_ordinary(config: dict[str, Any], body: dict[str, Any], until: float, claims) -> dict[str, Any] | None:
    """Keep ordinary offline hooks before connecting, including during the server cooldown."""
    payload = body["payload"]
    event = payload.get("hook_event_name")
    spool_record = body.get("record") if config["host"] in _SPOOL_RECORD_HOSTS else None
    spooled = (
        _spool(
            config,
            payload,
            body["observed_at"],
            clock=body.get("clock"),
            claims=claims,
            record=spool_record,
        )
        if config["host"] in _SPOOL_HOSTS and event in _SPOOLED
        else None
    )
    if _server_away(config) and (spooled is not None or event == "UserPromptSubmit"):
        _log(config, f"{event}: not sent, the server was away less than {AWAY_SECONDS:.0f} s ago")
        _settle_spool(config, spooled, body, None)
        return None
    with _bound_spool(spooled):
        answer = _post(config, body, until - time.monotonic())
    _settle_spool(config, spooled, body, answer)
    return answer


def _send_checked(config: dict[str, Any], body: dict[str, Any], until: float) -> dict[str, Any] | None:
    """Select the local spool policy; the transport always verifies before sending."""
    with ExitStack() as claims:
        if config["host"] != "antigravity" and not _private_rules(config):
            return _send_ordinary(config, body, until, claims)
        return _send_private(config, body, until, claims)


def _stamp_record_clocks(body: dict[str, Any]) -> None:
    """Persist per-line calibrated clocks onto fresh spooled record rows before leaving foreground."""
    record = body.get("record")
    envelope_clock = body.get("clock")
    if (
        not isinstance(record, dict)
        or not isinstance(envelope_clock, dict)
        or body.get("fresh_observation") is not True
    ):
        return
    lines = record.get("lines")
    if not isinstance(lines, list):
        return
    stamped = []
    changed = False
    for entry in lines:
        if isinstance(entry, list) and len(entry) == 2 and isinstance(entry[1], dict) and "clock" not in entry[1]:
            resolved = _fresh_clock_for(
                entry[1].get("occurred_at"), body, envelope_clock, _FRESH_RECORD_CLOCK_WINDOW_SECONDS
            )
            if resolved is not None:
                stamped.append([entry[0], {**entry[1], "clock": resolved}])
                changed = True
                continue
        stamped.append(entry)
    if changed:
        body["record"] = {**record, "lines": stamped}


def _send_private(config, body, until, claims):
    """Check before keeping a foreground spool copy; _post still re-verifies privacy after connecting."""
    payload = body["payload"]
    event = payload.get("hook_event_name")
    if _server_away(config) and event == "UserPromptSubmit":
        _log(config, f"{event}: not sent, the server was away less than {AWAY_SECONDS:.0f} s ago")
        return None
    if config["host"] not in _SPOOL_HOSTS or event not in _SPOOLED:
        return _post(config, body, until - time.monotonic())
    state = _private_check(config, body, until - time.monotonic())
    if state is None:
        _log(config, f"{event}: private state unverified, not sent")
        return None
    body, state = eligible_body(body, state, config["host"])
    if state.get("mode") == "full" and not (state["capture_blocked"] or state["recall_blocked"]):
        if config["host"] in _SPOOL_RECORD_HOSTS and body.get("record") is not None:
            _stamp_record_clocks(body)
            spooled = _spool(
                config,
                body["payload"],
                body["observed_at"],
                clock=body.get("clock"),
                claims=claims,
                record=body.get("record"),
            )
            _settle_spool(config, spooled, body, None)
        _log(config, f"{event}: deferred pre-private record while full private mode is active")
        return None
    if _private_drop(state, event):
        _log(config, f"{event}: private mode {state.get('mode')}, not sent")
        return _full_private_notice(state, event)
    if state["capture_blocked"]:
        body = _recall_only(body, config["host"])
        return _post(config, body, until - time.monotonic())
    _stamp_record_clocks(body)
    spool_record = body.get("record") if config["host"] in _SPOOL_RECORD_HOSTS else None
    if config["host"] not in _SPOOL_RECORD_HOSTS and state.get("record_only_scrubbed"):
        spooled = None
    else:
        spooled = _spool(
            config,
            body["payload"],
            body["observed_at"],
            clock=body.get("clock"),
            claims=claims,
            record=spool_record,
        )
    with _bound_spool(spooled):
        answer = _post(config, body, until - time.monotonic())
    _settle_spool(config, spooled, body, answer)
    return answer


# -- setup on this machine ---------------------------------------------------


def _empty_answer(path: object) -> str:
    """What a hook whose config did not load writes: nothing to add, as the host its config still names takes it
    (``EMPTY_ANSWER``), else "{}"."""
    try:
        host = json.loads(Path(str(path)).read_text(encoding="utf-8")).get("host")
    except (OSError, ValueError, AttributeError):
        host = None
    answer = EMPTY_ANSWER.get(host, "{}") if type(host) is str else "{}"
    return answer + "\n" if answer else ""


def _queue_report(config: dict, command: str) -> dict:
    result = {"sent": flush_spool(config)} if command == "flush" else {}
    if config["host"] == "hermes":
        result.update(hermes_queue.status(config))
    return result


def main(argv: list[str] | None = None) -> int:
    started = time.monotonic()
    args = list(sys.argv[1:] if argv is None else argv)
    command = args.pop(0) if args and args[0] in ("token", "flush", "status", "mcp") else "hook"
    parser = argparse.ArgumentParser(prog="scope-recall-remote-client")
    parser.add_argument("--config", required=True)
    parser.add_argument("--event", choices=("SessionStart", "PreInvocation", "PostInvocation", "Stop"))
    parsed = parser.parse_args(args)
    try:
        config = load_client_config(absolute_path(parsed.config, "config"))
        if command == "mcp":
            from .remote_mcp import serve

            return serve(config, _post)
        if command == "token":
            print(json.dumps({"token_sha256": make_token(config)}))
            return 0
        if command in {"flush", "status"}:
            print(json.dumps(_queue_report(config, command)))
            return 0
    except RemoteClientError as exc:
        if command == "hook":
            sys.stdout.write(_empty_answer(parsed.config))
            sys.stderr.write(f"SCOPE_RECALL_REMOTE:{exc}\n")
            return 0
        raise SystemExit(str(exc)) from None
    raw = sys.stdin.buffer.read(_MAX_STDIN + 1)
    result = run_hook(config, raw, started=started, event=parsed.event) if len(raw) <= _MAX_STDIN else {}
    if config["host"] == "antigravity":
        from .antigravity import answer

        result = answer(result, parsed.event or "")
    # ASCII only, as the local hook writes it: a pipe on Windows carries the system code page (GBK on a Chinese
    # Windows, under -I whatever PYTHONUTF8 says), and the host reads UTF-8, so recalled Chinese text arrived
    # garbled or not at all.  Nothing to add is written as the local hook writes it for this client (EMPTY_ANSWER).
    if result or EMPTY_ANSWER[config["host"]]:
        sys.stdout.write(json.dumps(result, ensure_ascii=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
