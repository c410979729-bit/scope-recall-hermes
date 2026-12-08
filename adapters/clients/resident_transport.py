"""Loopback endpoint discovery, request parsing, and the hook-side Recaller client."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import secrets
import time
from pathlib import Path
from typing import Any

from ..._version import __version__
from ...host_registry import RESIDENT_HOSTS
from ...runtime.local_reranker import (
    NONCE_HEADER as _NONCE,
)
from ...runtime.local_reranker import (
    PROOF_HEADER as _PROOF,
)
from ...runtime.local_reranker import (
    RERANK_MAX_SECONDS,
    validate_rerank_max_length,
)
from ...runtime.local_reranker import (
    loopback_hello as _hello,
)
from ...runtime.local_reranker import (
    loopback_proof as _proof,
)
from ...runtime.local_reranker import (
    matches_loopback_proof as _proven,
)
from ..shared_entries import read_attachment

MAX_REQUEST_BYTES = 7 * 65536
RERANK_MAX_BYTES = 262144
CONNECT_SECONDS = 0.3
PROOF_SECONDS = 0.5
MAX_TRIED = 2
FIND_SECONDS = 1.0
ANSWER_MARGIN_SECONDS = 0.3
RESIDENT_DEFAULT_MINUTES: dict[str, int] = dict.fromkeys(RESIDENT_HOSTS, 120)


def endpoints(home: Path | str) -> Path:
    """Return the current user's endpoint directory for the attached library.

    The library path, rather than an entry or host name, makes every local client discover the same process.
    Unattached homes retain an isolated directory for compatibility with local callers. On Windows the directory
    is under the user's home and outside AppData: the processes of a packaged application get a private copy of the
    AppData folders they create, which no other process of the same user sees.
    """
    home = Path(home).expanduser().resolve()
    attachment = read_attachment(home)
    library = Path(attachment.root).resolve() if attachment is not None else home
    digest = hashlib.sha256(os.path.normcase(str(library)).encode("utf-8")).hexdigest()[:16]
    return Path.home() / ".cache" / "scope-recall" / "hook-endpoints" / digest


def _other_resident(folder: Path, paths: list[Path], info: dict[str, Any]) -> bool:
    """Old-location-only residents cannot answer current hooks, even when their version matches."""
    return info.get("version") != __version__ or all(path.parent != folder for path in paths)


def _bearer_token(header: object) -> str | None:
    if type(header) is not str or not header.startswith("Bearer "):
        return None
    token = header[len("Bearer ") :].strip()
    return token or None


def _rerank_request(body: bytes) -> dict[str, Any]:
    request = json.loads(body.decode("utf-8"))
    if not isinstance(request, dict):
        raise ValueError("rerank_request")
    query, documents, remaining = request.get("query"), request.get("documents"), request.get("remaining")
    if (
        type(query) is not str
        or not isinstance(documents, list)
        or len(documents) > 128
        or any(type(doc) is not str for doc in documents)
        or not isinstance(remaining, (int, float))
        or isinstance(remaining, bool)
        or not 0.0 < remaining < math.inf
    ):
        raise ValueError("rerank_request")
    validated = {"query": query, "documents": documents, "remaining": float(min(remaining, RERANK_MAX_SECONDS))}
    if "max_length" in request:
        validated["max_length"] = validate_rerank_max_length(request["max_length"])
    return validated


def _request(body: bytes) -> dict[str, Any]:
    request = json.loads(body.decode("utf-8"))
    payload, refs, gaps, remaining = request["payload"], request["current_refs"], request["gaps"], request["remaining"]
    if (
        type(payload) is not dict
        or type(refs) is not list
        or len(refs) > 64
        or not all(type(ref) is str and len(ref) <= 200 for ref in refs)
        or type(gaps) is not list
        or len(gaps) > 64
        or not all(type(gap) is str and len(gap) <= 200 for gap in gaps)
        or type(remaining) not in (int, float)
        or not 0.0 <= remaining <= 10.0
    ):
        raise ValueError("request")
    route = {key: request[key] for key in ("home", "host") if key in request}
    if route and (
        set(route) != {"home", "host"}
        or type(route["home"]) is not str
        or not Path(route["home"]).is_absolute()
        or route["host"] not in RESIDENT_DEFAULT_MINUTES
    ):
        raise ValueError("request_route")
    return {
        "payload": payload,
        "current_refs": tuple(refs),
        "gaps": tuple(gaps),
        "remaining": float(remaining),
        **route,
    }


def remove_quietly(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _named(folder: Path) -> list[Path]:
    """The names in a folder, newest first; one removed while this looks is passed over."""
    found = []
    try:
        paths = list(folder.glob("*.json"))
    except OSError:
        return []
    for path in paths:
        try:
            found.append((path.stat().st_mtime, path))
        except OSError:
            continue
    return [path for _mtime, path in sorted(found, key=lambda item: item[0], reverse=True)]


class Recaller:
    """The hook's side: asks the newest server of its entry for one prompt's recall (``handler.resident_recall``).

    ``outcome`` says how it went, for the hook's stderr: ``answered``; ``late`` (a server took the prompt and did not
    answer in time); ``busy`` (its recalls all taken, or one of them stuck); ``refused`` (it could not read this
    request); ``unproven`` (no proof in time, a
    program on the port, or a broken answer: the name is removed); ``none`` (no server of this entry, host and version
    runs).  The hook says what it did with an answer (``handler._resident_answer``): ``failed:<reason>`` when the
    server's recall failed, or came back empty because its read did not finish (``recall_incomplete``),
    ``without_vectors:<gap>`` when the hook's own recall had its vector search and the server's did not, ``slow`` when
    the hook's own, with it, was done first, and ``late`` when no answer came before the hook's own time was up."""

    def __init__(self, home: Path | str, host: str) -> None:
        self.home = Path(home)
        self.host = host
        self.outcome: str | None = None

    def _live_endpoints(self) -> list[tuple[Path, dict[str, Any], int, str]]:
        """Discover live endpoints matching this home, host, and version, resident servers first."""
        from ...runtime.process_probe import probe_process

        try:
            folder = endpoints(self.home)
        except RuntimeError:
            return []
        named = []
        for path in _named(folder):
            try:
                info = json.loads(path.read_text(encoding="utf-8"))
                port, token, pid = int(info["port"]), str(info["token"]), int(info["pid"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            named.append((path, info, port, token, pid))
        # A resident server first, newest first within each kind (the sort keeps the order): it stays warm, while a
        # server the client just started with a conversation may still be opening its vector store.
        named.sort(key=lambda item: item[1].get("resident") is not True)
        live: list[tuple[Path, dict[str, Any], int, str]] = []
        for path, info, port, token, pid in named:
            try:
                state = probe_process(pid)
            except (OSError, ValueError):
                continue
            # Its process is gone, or another holds its id: our own server runs as this user, so its start time can
            # be read, and one that cannot (another account's process) is not it.
            if not state.running or state.start_token != info.get("start"):
                remove_quietly(path)
                continue
            # A server started before an upgrade runs the code it was started with, until its client restarts.
            if info.get("host") not in (self.host, "*") or info.get("version") != __version__:
                continue
            live.append((path, info, port, token))
        return live

    def __call__(
        self, payload: dict[str, Any], current_refs: tuple[str, ...], gaps: tuple[str, ...], budget: float
    ) -> tuple[dict[str, Any], dict[str, Any]] | None:
        started = time.monotonic()
        self.outcome = "none"
        request = {
            "home": str(self.home.resolve()),
            "host": self.host,
            "payload": payload,
            "current_refs": list(current_refs),
            "gaps": list(gaps),
        }
        tried = 0
        until = started + budget
        for path, _info, port, token in self._live_endpoints():
            if tried >= MAX_TRIED or (tried > 0 and time.monotonic() - started > FIND_SECONDS):
                break
            if time.monotonic() >= until - ANSWER_MARGIN_SECONDS - 0.5:
                break
            tried += 1
            outcome, answer = self._exchange(port, token, request, until=until)
            if outcome == "answered":
                self.outcome = outcome
                return answer
            if outcome == "unproven":
                remove_quietly(path)
            self.outcome = outcome
            if outcome in ("late", "refused"):
                return None  # the next would take this request no differently
        return None

    def wait_for_endpoint(self, timeout_seconds: float, *, poll_seconds: float = 0.05) -> bool:
        """Wait boundedly for a newly started live endpoint to advertise itself."""
        if timeout_seconds <= 0:
            return bool(self._live_endpoints())
        deadline = time.monotonic() + timeout_seconds
        while True:
            if self._live_endpoints():
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(poll_seconds, remaining))

    def rerank(self, query: str, documents: list[str], budget: float) -> dict[str, Any] | None:
        """Score candidate documents via a live resident endpoint's proof-authenticated ``/rerank`` route."""
        if (
            type(query) is not str
            or not isinstance(documents, list)
            or not documents
            or type(budget) not in (int, float)
            or not math.isfinite(budget)
            or budget <= 0
        ):
            return None
        started = time.monotonic()
        until = started + float(budget)
        tried = 0
        for path, info, port, token in self._live_endpoints():
            if info.get("rerank") is not True:
                continue
            if tried >= MAX_TRIED or (tried > 0 and time.monotonic() - started > FIND_SECONDS):
                break
            wait = until - time.monotonic()
            if wait <= 0.05:
                break
            tried += 1
            answer, proven = self._post_rerank(
                port,
                token,
                {"query": query, "documents": list(documents), "remaining": min(RERANK_MAX_SECONDS, wait)},
                until=until,
            )
            if not proven:
                remove_quietly(path)
                continue
            if answer is not None:
                return answer
        return None

    def _post_rerank(
        self, port: int, token: str, payload: dict[str, Any], *, until: float
    ) -> tuple[dict[str, Any] | None, bool]:
        initial_wait = max(0.05, until - time.monotonic())
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=min(CONNECT_SECONDS, initial_wait))
        try:
            body = json.dumps(payload, ensure_ascii=True).encode("ascii")
            if len(body) > RERANK_MAX_BYTES:
                return None, True
            connection.connect()
            stream = connection.sock
            proof = _hello(connection, token, until - time.monotonic())
            if proof != "ok" or stream is None or connection.sock is not stream:
                return None, proof == "busy" or time.monotonic() >= until
            wait = until - time.monotonic()
            if wait <= 0.05:
                return None, True
            nonce = secrets.token_hex(16)
            headers = {
                _NONCE: nonce,
                "Content-Type": "application/json",
                _PROOF: _proof(token, "rerank", nonce, hashlib.sha256(body).hexdigest()),
            }
            stream.settimeout(wait)
            connection.request("POST", "/rerank", body=body, headers=headers)
            response = connection.getresponse()
            data = response.read()
            if response.status != 200:
                return None, response.status in (400, 503)
            if not _proven(response.getheader(_PROOF), token, "rerank", nonce, hashlib.sha256(data).hexdigest()):
                return None, False
            parsed = json.loads(data.decode("utf-8"))
            if not isinstance(parsed, dict) or not isinstance(parsed.get("scores"), list):
                return None, False
            return parsed, True
        except (TimeoutError, OSError, http.client.HTTPException, ValueError, UnicodeError):
            return None, True
        finally:
            connection.close()

    @staticmethod
    def _parse_recall_response(
        response: http.client.HTTPResponse, data: bytes, token: str, nonce: str
    ) -> tuple[str, Any]:
        if response.status == 503:
            return "busy", None
        if response.status == 400:
            return "refused", None  # this request, not the server: its name stays
        if response.status != 200 or not _proven(
            response.getheader(_PROOF), token, "answer", nonce, hashlib.sha256(data).hexdigest()
        ):
            return "unproven", None
        answer = json.loads(data.decode("ascii"))
        return "answered", (answer["result"], answer["diagnostics"])

    def _exchange(self, port: int, token: str, request: dict[str, Any], *, until: float) -> tuple[str, Any]:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=CONNECT_SECONDS)
        try:
            try:
                connection.connect()
            except OSError:
                return "none", None  # busy or gone; the name stays for its process's own check above
            proof = _hello(connection, token, min(PROOF_SECONDS, until - time.monotonic()))
            if proof != "ok":
                return proof, None
            # The server's time is what is left now, after finding and checking it, less the answer's way back.
            wait = until - time.monotonic()
            if wait - ANSWER_MARGIN_SECONDS < 0.5:
                return "none", None  # never sent: the server did nothing wrong
            body = json.dumps(
                {**request, "remaining": min(10.0, wait - ANSWER_MARGIN_SECONDS)}, ensure_ascii=True
            ).encode("ascii")
            if len(body) > MAX_REQUEST_BYTES:
                return "none", None
            nonce = secrets.token_hex(16)
            headers = {
                _NONCE: nonce,
                "Content-Type": "application/json",
                _PROOF: _proof(token, "recall", nonce, hashlib.sha256(body).hexdigest()),
            }
            try:
                connection.sock.settimeout(wait)
                connection.request("POST", "/recall", body=body, headers=headers)
                response = connection.getresponse()
                data = response.read()
            except TimeoutError:
                return "late", None
            except (OSError, http.client.HTTPException):
                return "unproven", None
            return self._parse_recall_response(response, data, token, nonce)
        except (ValueError, KeyError, TypeError):
            return "unproven", None
        finally:
            connection.close()
