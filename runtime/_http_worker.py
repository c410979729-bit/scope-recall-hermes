"""Private stdlib HTTP(S) worker for the bounded auxiliary transport."""

from __future__ import annotations

import base64
import functools
import http.client
import io
import json
import math
import runpy
import select
import socket
import ssl
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

# -I executes this file without importing the package. Load only the pure
# policy module at its installed sibling path; never search cwd or PYTHONPATH.
_POLICY = runpy.run_path(str(Path(__file__).resolve().parents[1] / "core" / "endpoint_policy.py"))

MAX_REQUEST_BYTES = 3 * 1024 * 1024
_REQUEST_KEYS = frozenset({"url", "body_b64", "headers", "timeout_seconds", "max_response_bytes"})
#: The one key a caller may add: permission to send plaintext HTTP to a host that is not this machine (the route's
#: ``allow_insecure_endpoint``); loopback HTTP needs none.  A request without it is held to HTTPS and loopback.
_OPTIONAL_REQUEST_KEYS = frozenset({"allow_insecure"})


class _Failure(Exception):
    """One bounded error reply; the closed vocabulary is what the parent accepts."""

    def __init__(self, error: str) -> None:
        super().__init__(error)
        self.error = error


def _result(
    *,
    ok: bool,
    status: int | None = None,
    body: bytes = b"",
    error: str | None = None,
    phase: str | None = None,
    elapsed_ms: int | None = None,
) -> bytes:
    payload: dict[str, object] = {
        "ok": ok,
        "status": status,
        "body_b64": base64.b64encode(body).decode("ascii"),
    }
    if error is not None:
        payload["error"] = error
        if phase is not None:
            payload.update(phase=phase, elapsed_ms=elapsed_ms)
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _proxy_authorization_from_url(proxy_url: str) -> dict[str, str]:
    parsed = urllib.parse.urlparse(proxy_url)
    if parsed.username is None and parsed.password is None:
        return {}
    user = urllib.parse.unquote(parsed.username or "")
    password = urllib.parse.unquote(parsed.password or "")
    token = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
    return {"Proxy-Authorization": f"Basic {token}"}


def _resolve_http_proxy(target_hostname: str) -> tuple[str, str, int, dict[str, str]] | None:
    if urllib.request.proxy_bypass(target_hostname):
        return None
    proxies = urllib.request.getproxies()
    proxy_url = proxies.get("https") or proxies.get("http")
    if not proxy_url:
        return None
    parsed = urllib.parse.urlparse(proxy_url)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("proxy")
    port = parsed.port or (443 if scheme == "https" else 80)
    return scheme, parsed.hostname, port, _proxy_authorization_from_url(proxy_url)


def _plaintext_headers(headers: dict[str, str]) -> dict[str, str]:
    """Strip credential header names with the same policy as URL queries."""
    return {name: value for name, value in headers.items() if not _POLICY["is_credential_key"](name)}


def _mark_idle(connection: http.client.HTTPConnection) -> None:
    """Stamp the connection this worker keeps between requests (see ``_still_open``).

    The stamp is a dynamic attribute, so it is set through ``vars`` rather than
    a declared one: ``HTTPConnection`` has no such field.
    """
    vars(connection)["scope_recall_idle_since"] = time.monotonic()


def _headers_and_body(request: dict, *, plaintext: bool) -> tuple[dict[str, str], str]:
    """Read the request's headers and body, stripping credentials when plaintext."""
    headers, body_b64 = request["headers"], request["body_b64"]
    if not isinstance(headers, dict) or type(body_b64) is not str:
        raise _Failure("http_protocol")
    return (_plaintext_headers(headers) if plaintext else headers), body_b64


class _TLSInTLSRawIO(io.RawIOBase):
    """Stream adapter exposing `_TLSInTLSSocket.recv_into` to `io.BufferedReader`."""

    def __init__(self, transport: _TLSInTLSSocket) -> None:
        self._transport = transport
        self._closed_ref = False

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        return self._transport.recv_into(buffer)

    def close(self) -> None:
        if self._closed_ref:
            return
        self._closed_ref = True
        try:
            super().close()
        finally:
            self._transport._decref_socketios()


class _TLSInTLSSocket:
    """Layer an inner TLS session over an already-TLS proxy socket via ``ssl.MemoryBIO``."""

    def __init__(self, outer: ssl.SSLSocket, context: ssl.SSLContext, *, server_hostname: str) -> None:
        self._outer = outer
        self._incoming = ssl.MemoryBIO()
        self._outgoing = ssl.MemoryBIO()
        self._io_refs = 0
        self._closed = False
        self._real_closed = False
        self._ssl = context.wrap_bio(self._incoming, self._outgoing, server_hostname=server_hostname)
        self._drive(self._ssl.do_handshake)

    def _flush_outgoing(self) -> None:
        pending = self._outgoing.read()
        if pending:
            self._outer.sendall(pending)

    def _drive(self, operation):
        while True:
            try:
                result = operation()
            except ssl.SSLWantReadError:
                self._flush_outgoing()
                if self._incoming.eof:
                    raise ssl.SSLEOFError("tls_in_tls_eof") from None
                chunk = self._outer.recv(16_384)
                if not chunk:
                    self._incoming.write_eof()
                else:
                    self._incoming.write(chunk)
            except ssl.SSLWantWriteError:
                self._flush_outgoing()
            else:
                self._flush_outgoing()
                return result

    def sendall(self, data: bytes | bytearray | memoryview) -> None:
        view = memoryview(data)
        sent = 0
        while sent < len(view):
            written = self._drive(functools.partial(self._ssl.write, view[sent:]))
            if written <= 0:
                raise OSError("tls_in_tls_write_failed")
            sent += written

    def recv(self, size: int = 16_384) -> bytes:
        return self._drive(functools.partial(self._ssl.read, size))

    def recv_into(self, buffer, nbytes: int | None = None) -> int:
        limit = len(buffer) if nbytes is None or nbytes == 0 else nbytes
        count = self._drive(functools.partial(self._ssl.read, limit, buffer))
        return count if isinstance(count, int) else len(count)

    def makefile(self, mode: str = "r", buffering: int = -1):
        if mode != "rb":
            raise ValueError(f"unsupported mode: {mode}")
        self._io_refs += 1
        raw = _TLSInTLSRawIO(self)
        if buffering == 0:
            return raw
        return io.BufferedReader(raw, buffer_size=buffering if buffering > 0 else io.DEFAULT_BUFFER_SIZE)

    def _decref_socketios(self) -> None:
        if self._io_refs > 0:
            self._io_refs -= 1
        if self._closed and self._io_refs <= 0:
            self._real_close()

    def settimeout(self, timeout: float | None) -> None:
        self._outer.settimeout(timeout)

    def fileno(self) -> int:
        return self._outer.fileno()

    def pending(self) -> int:
        return self._ssl.pending() + self._incoming.pending + self._outer.pending()

    def _real_close(self) -> None:
        if self._real_closed:
            return
        self._real_closed = True
        try:
            if self._outer.fileno() != -1:
                try:
                    self._outer.settimeout(0.2)
                    self._ssl.unwrap()
                except (OSError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
                    pass
                try:
                    self._flush_outgoing()
                except OSError:
                    pass
        finally:
            self._outer.close()

    def close(self) -> None:
        self._closed = True
        if self._io_refs <= 0:
            self._real_close()


class _HTTPSProxyConnection(http.client.HTTPSConnection):
    """TLS-to-proxy HTTPS CONNECT tunnel, followed by end-to-end TLS to the target origin."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host, port, context=context)
        self._tls_context = context

    def connect(self) -> None:
        raw = socket.create_connection((self.host, self.port), self.timeout)
        outer: ssl.SSLSocket | None = None
        try:
            outer = self._tls_context.wrap_socket(raw, server_hostname=self.host)
        except Exception:
            raw.close()
            raise
        self.sock = outer
        tunnel_host = self._tunnel_host  # pyright: ignore[reportAttributeAccessIssue]
        if not tunnel_host:
            return
        try:
            self._tunnel()  # pyright: ignore[reportAttributeAccessIssue]
            self.sock = _TLSInTLSSocket(outer, self._tls_context, server_hostname=tunnel_host)  # type: ignore[assignment]
        except Exception:
            self.close()
            raise


def _open_https_connection(target_hostname: str, target_port: int, *, deadline: float) -> http.client.HTTPSConnection:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    ssl_context = ssl.create_default_context()
    proxy = _resolve_http_proxy(target_hostname)
    if proxy is None:
        connection = http.client.HTTPSConnection(target_hostname, target_port, context=ssl_context)
        connection.timeout = remaining
        return connection
    proxy_scheme, proxy_host, proxy_port, tunnel_headers = proxy
    conn_cls = _HTTPSProxyConnection if proxy_scheme == "https" else http.client.HTTPSConnection
    connection = conn_cls(proxy_host, proxy_port, context=ssl_context)
    connection.timeout = remaining
    connection.set_tunnel(target_hostname, target_port, headers=tunnel_headers or None)
    return connection


def _parse_request(
    raw: bytes,
) -> tuple[urllib.parse.ParseResult, bytes, dict[str, str], float, int, bool]:
    """Validate the parent's request line; each failure names one field's fault.

    The last value is whether the request goes out in plaintext: HTTP to this machine, or to another host when the
    request carries ``allow_insecure``.
    """
    try:
        request = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError):
        raise _Failure("http_protocol") from None
    if not isinstance(request, dict) or not (_REQUEST_KEYS <= set(request) <= _REQUEST_KEYS | _OPTIONAL_REQUEST_KEYS):
        raise _Failure("http_protocol")
    allow_insecure = request.get("allow_insecure", False)
    if type(allow_insecure) is not bool:
        raise _Failure("http_protocol")
    url = request["url"]
    if not _POLICY["endpoint_scheme_allowed"](url, allow_insecure=allow_insecure):
        raise _Failure("endpoint_invalid")
    parsed = urllib.parse.urlparse(url)
    plaintext = parsed.scheme == "http"
    headers, body_b64 = _headers_and_body(request, plaintext=plaintext)
    timeout_seconds, max_response_bytes = request["timeout_seconds"], request["max_response_bytes"]
    if (
        type(timeout_seconds) not in (int, float)
        or not math.isfinite(float(timeout_seconds))
        or float(timeout_seconds) <= 0
    ):
        raise _Failure("timeout")
    if type(max_response_bytes) is not int or max_response_bytes <= 0:
        raise _Failure("response_limit")
    # Proxy credentials come only from the proxy URL, never from the caller.
    if any(
        type(key) is not str or type(value) is not str or key.lower() == "proxy-authorization"
        for key, value in headers.items()
    ):
        raise _Failure("http_protocol")
    try:
        body = base64.b64decode(body_b64.encode("ascii"), validate=True)
    except (UnicodeError, ValueError):
        raise _Failure("http_protocol") from None
    return parsed, body, headers, float(timeout_seconds), max_response_bytes, plaintext


#: A connection idle longer than this is not used again.  A server or a proxy closes an idle keep-alive connection
#: after a time of its own, and a request sent on it fails at once (``network_error``, ``http_protocol``) where a new
#: connection would be answered: a worker kept between a server's prompts sits idle between every two.  A request is
#: still never sent twice.
IDLE_REUSE_SECONDS = 30.0


def _still_open(connection: http.client.HTTPConnection) -> bool:
    """Whether a cached connection may carry the next request: idle for less than ``IDLE_REUSE_SECONDS``, and with
    nothing to read on it, which on an idle connection is its server's end of stream."""
    sock = connection.sock
    idle_since = getattr(connection, "scope_recall_idle_since", None)
    if sock is None or idle_since is None or time.monotonic() - idle_since > IDLE_REUSE_SECONDS:
        return False
    if isinstance(sock, _TLSInTLSSocket) and sock.pending() > 0:
        return False
    try:
        readable, _writable, _failed = select.select([sock], [], [], 0)
    except (OSError, ValueError):
        return False
    return not readable


def _take_connection(
    parsed, headers: dict[str, str], deadline: float, connections: dict | None, *, plaintext: bool = False
):
    """The cached connection for this origin and header set while it is still open, else a fresh one.

    A persistent worker keeps at most one connection; anything cached for a
    different key is closed rather than left half-open.
    """
    default_port = 80 if plaintext else 443
    cache_key = (parsed.scheme, parsed.hostname, parsed.port or default_port, tuple(sorted(headers.items())))
    connection = None
    try:
        if connections is not None:
            connection = connections.pop(cache_key, None)
            for old in connections.values():
                old.close()
            connections.clear()
            if connection is not None and not _still_open(connection):
                connection.close()
                connection = None
        if connection is None:
            if plaintext:
                connection = _open_plaintext_connection(parsed.hostname, parsed.port or 80, deadline=deadline)
            else:
                connection = _open_https_connection(parsed.hostname, parsed.port or 443, deadline=deadline)
    except ValueError:
        raise _Failure("http_protocol") from None
    return cache_key, connection


def _open_plaintext_connection(
    target_hostname: str, target_port: int, *, deadline: float
) -> http.client.HTTPConnection:
    """A plain connection to this machine.  No TLS, and no proxy: a loopback
    model server is reached directly, and a proxy would take the request away
    from this machine."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    connection = http.client.HTTPConnection(target_hostname, target_port)
    connection.timeout = remaining
    return connection


def _arm(connection: http.client.HTTPConnection, deadline: float, *, sock=None) -> float:
    """Fail now if the deadline passed; otherwise bound the next socket operation by it."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _Failure("timeout")
    active = connection.sock if connection.sock is not None else sock
    if active is not None:
        fileno = getattr(active, "fileno", None)
        if fileno is None:
            if not getattr(active, "_real_closed", False):
                active.settimeout(remaining)
        else:
            try:
                fd = fileno()
            except (OSError, ValueError):
                fd = -1
            if fd != -1:
                active.settimeout(remaining)
    return remaining


def _finish_connection(
    connection: http.client.HTTPConnection | None,
    response: http.client.HTTPResponse | None,
    *,
    reusable: bool,
    connections: dict | None,
    cache_key,
) -> None:
    """Close non-reusable responses/sockets or return a healthy keep-alive connection to the pool."""
    if not reusable and response is not None:
        response.close()
    if connection is not None:
        if reusable and connections is not None:
            _mark_idle(connection)
            connections[cache_key] = connection
        else:
            connection.close()


def _request(raw: bytes, connections: dict | None = None, *, progress=None) -> bytes:
    try:
        parsed, body, headers, timeout_seconds, max_response_bytes, plaintext = _parse_request(raw)
    except _Failure as failure:
        return _result(ok=False, error=failure.error)
    began = time.monotonic()
    deadline = began + timeout_seconds
    phase = "connect"
    cache_key = None
    connection: http.client.HTTPConnection | None = None
    response: http.client.HTTPResponse | None = None
    chunks: list[bytes] = []
    status: int | None = None
    reusable = False
    try:
        _notify(progress, phase)
        cache_key, connection = _take_connection(parsed, headers, deadline, connections, plaintext=plaintext)
        remaining = _arm(connection, deadline)
        if connection.sock is None:
            connection.timeout = remaining
            connection.connect()
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        phase = "read"
        _notify(progress, phase)
        _arm(connection, deadline)
        connection.request("POST", path, body=body, headers=headers)
        sock = connection.sock
        _arm(connection, deadline, sock=sock)
        response = connection.getresponse()
        status = response.status
        if 300 <= status < 400:
            raise _Failure("http_redirect")
        total = 0
        read_chunk = getattr(response, "read1", None) or response.read
        isclosed = getattr(response, "isclosed", None)
        while not (isclosed is not None and isclosed()):
            _arm(connection, deadline, sock=sock)
            # HTTPResponse.read1() preserves Content-Length/chunked framing and
            # keep-alive state while returning after each underlying read so
            # slow trickle responses cannot outlive the total request deadline.
            piece = read_chunk(min(65_536, max_response_bytes - total + 1))
            if not piece:
                break
            total += len(piece)
            if total > max_response_bytes:
                raise _Failure("response_limit")
            chunks.append(piece)
        reusable = status < 400 and not response.will_close and connection.sock is not None
        return _result(ok=True, status=status, body=b"".join(chunks))
    except _Failure as failure:
        return _result(
            ok=False,
            status=status,
            body=b"".join(chunks),
            error=failure.error,
            phase=phase,
            elapsed_ms=round((time.monotonic() - began) * 1000),
        )
    except socket.timeout:
        return _result(
            ok=False,
            status=status,
            body=b"".join(chunks),
            error="timeout",
            phase=phase,
            elapsed_ms=round((time.monotonic() - began) * 1000),
        )
    except http.client.HTTPException:
        return _result(
            ok=False,
            status=status,
            body=b"".join(chunks),
            error="http_protocol",
            phase=phase,
            elapsed_ms=round((time.monotonic() - began) * 1000),
        )
    except OSError:
        return _result(
            ok=False,
            status=status,
            body=b"".join(chunks),
            error="network_error",
            phase=phase,
            elapsed_ms=round((time.monotonic() - began) * 1000),
        )
    finally:
        _finish_connection(
            connection,
            response,
            reusable=reusable,
            connections=connections,
            cache_key=cache_key,
        )


def _notify(progress, phase: str) -> None:
    """Publish a socket phase only when the parent requested progress frames."""
    if progress is not None:
        progress(phase)


def _progress(phase: str) -> None:
    """Tell a persistent parent which socket stage it is waiting for, without request data."""
    sys.stdout.buffer.write(json.dumps({"phase": phase}).encode("ascii") + b"\n")
    sys.stdout.buffer.flush()


def main() -> int:
    if sys.argv[1:] == ["--persistent"]:
        connections = {}
        try:
            while True:
                raw = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 2)
                if not raw:
                    break
                if len(raw) > MAX_REQUEST_BYTES + 1 or not raw.endswith(b"\n"):
                    sys.stdout.buffer.write(_result(ok=False, error="request_limit") + b"\n")
                    sys.stdout.buffer.flush()
                    break
                sys.stdout.buffer.write(_request(raw, connections, progress=_progress) + b"\n")
                sys.stdout.buffer.flush()
        finally:
            for connection in connections.values():
                connection.close()
        return 0
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if len(raw) > MAX_REQUEST_BYTES:
        sys.stdout.buffer.write(_result(ok=False, error="request_limit"))
        sys.stdout.buffer.flush()
        return 0
    sys.stdout.buffer.write(_request(raw))
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
