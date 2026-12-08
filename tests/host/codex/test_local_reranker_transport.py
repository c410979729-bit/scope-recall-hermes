"""Exercise signed resident HTTP and standalone Bearer transport over TCP."""

import hashlib
import hmac
import http.client
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from scope_recall.adapters.clients import local_endpoint
from scope_recall.runtime import local_reranker as rerank

from tests.unit.test_v410_local_reranker import _endpoint_record, _isolated_cache_env, _manual_model, fake_runtime


@pytest.fixture
def endpoint_start(tmp_path, monkeypatch, fake_runtime):
    model = tmp_path / "model"
    monkeypatch.setenv("SCOPE_RECALL_MODEL_CACHE_DIR", str(model))
    monkeypatch.setattr(local_endpoint, "ADVERTISE_SECONDS", 0.025)
    monkeypatch.setattr(rerank, "find_spec", lambda _name: object())
    endpoints = []

    def start(*, resident=True, ready=True):
        if ready:
            _manual_model(model)
        home = tmp_path / "entry"
        endpoint = local_endpoint.HookEndpoint(home, "codex", resident=resident)
        endpoint.start()
        endpoints.append(endpoint)
        return endpoint

    yield start, model
    for endpoint in endpoints:
        endpoint.stop()


def _post(endpoint, payload, *, authenticated=True):
    connection = http.client.HTTPConnection("127.0.0.1", endpoint.port, timeout=2)
    try:
        headers = {"Authorization": f"Bearer {endpoint.token}"} if authenticated else {}
        connection.request("POST", "/rerank", json.dumps(payload), headers)
        with connection.getresponse() as response:
            return response.status, json.loads(response.read()), response.getheader(rerank.PROOF_HEADER)
    finally:
        connection.close()


@pytest.mark.parametrize("budget", [2, 60])
def test_loopback_auth_and_real_http_round_trip(endpoint_start, monkeypatch, budget):
    start, _ = endpoint_start
    endpoint = start()
    requests = []
    real_handle = rerank.handle_rerank_payload

    def score(payload, **options):
        requests.append(payload)
        return real_handle(payload, **options)

    monkeypatch.setattr(rerank, "handle_rerank_payload", score)
    documents = ["甲", "乙"]
    scores = rerank.LoopbackRerankClient(endpoint.path.parent).score_pairs("查询", documents, remaining_seconds=budget)
    assert scores == pytest.approx([0.119202922, 0.880797078])
    assert len(requests) == 1
    assert requests[0]["query"] == "查询" and requests[0]["documents"] == documents
    assert 0 < requests[0]["remaining"] <= min(30, budget)
    if budget == 60:
        assert requests[0]["remaining"] == 30


@pytest.mark.parametrize("max_length", [None, 128])
def test_http_rerank_uses_default_or_explicit_max_length(endpoint_start, fake_runtime, max_length):
    start, _ = endpoint_start
    endpoint = start()
    payload = {"query": "query", "documents": ["document"], "remaining": 2}
    if max_length is not None:
        payload["max_length"] = max_length
    assert _post(endpoint, payload)[0] == 200
    assert fake_runtime.truncation == [512, max_length or 384]


@pytest.mark.parametrize("max_length", [True, 0, 8193, None])
def test_http_rejects_invalid_max_length(endpoint_start, fake_runtime, max_length):
    start, _ = endpoint_start
    endpoint = start()
    payload = {"query": "query", "documents": ["document"], "remaining": 2, "max_length": max_length}
    assert _post(endpoint, payload)[0] == 400
    assert not fake_runtime.sessions


@pytest.mark.parametrize("resident", [True, False])
def test_bearer_is_independent_and_requires_resident(endpoint_start, resident):
    start, _ = endpoint_start
    endpoint = start(resident=resident)
    payload = {"query": "query", "documents": ["document"], "remaining": 60}
    assert _post(endpoint, payload, authenticated=False)[0] == 401
    status, body, proof = _post(endpoint, payload)
    assert proof is None
    if resident:
        assert status == 200 and body["scores"] == pytest.approx([0.119202922])
    else:
        assert status == 503 and body == {"error": "local_reranker_not_resident"}


def test_concurrency_refuses_before_read_and_preserves_record(endpoint_start):
    start, _ = endpoint_start
    endpoint = start()
    client = rerank.LoopbackRerankClient(endpoint.path)
    recaller = local_endpoint.Recaller(endpoint.home, "codex")
    for _ in range(4):
        assert endpoint.rerank_slots.acquire(blocking=False)
    connection = http.client.HTTPConnection("127.0.0.1", endpoint.port, timeout=1)
    try:
        connection.putrequest("POST", "/rerank")
        connection.putheader("Authorization", f"Bearer {endpoint.token}")
        connection.putheader("Content-Length", "120")
        connection.endheaders()
        with connection.getresponse() as response:
            assert response.status == 503 and json.loads(response.read()) == {"error": "rerank_busy"}
        with pytest.raises(rerank.LocalRerankerError, match="endpoint_refused"):
            client.score_pairs("query", ["document"], remaining_seconds=2)
        assert recaller.rerank("query", ["document"], 2) is None
        assert endpoint.path.is_file()
    finally:
        connection.close()
        for _ in range(4):
            endpoint.rerank_slots.release()

    with endpoint.lock:
        endpoint.inflight[0] = time.monotonic() - 1
    try:
        assert recaller.rerank("query", ["document"], 2) is None
        assert endpoint.path.is_file()
    finally:
        with endpoint.lock:
            endpoint.inflight.pop(0)
    assert recaller.rerank("query", ["document"], 2)["scores"] == pytest.approx([0.119202922])


def test_rerank_upload_has_one_absolute_deadline(endpoint_start, monkeypatch):
    start, _ = endpoint_start
    endpoint = start()
    monkeypatch.setattr(local_endpoint, "RERANK_READ_TIMEOUT_SECONDS", 0.2)
    connection = http.client.HTTPConnection("127.0.0.1", endpoint.port, timeout=1)
    done = threading.Event()

    def send_fragments():
        while not done.wait(0.03):
            try:
                connection.send(b"x")
            except OSError:
                break

    connection.putrequest("POST", "/rerank")
    connection.putheader("Authorization", f"Bearer {endpoint.token}")
    connection.putheader("Content-Length", "120")
    connection.endheaders()
    thread = threading.Thread(target=send_fragments)
    thread.start()
    try:
        with connection.getresponse() as response:
            assert response.status == 408 and json.loads(response.read()) == {"error": "request_timeout"}
    finally:
        done.set()
        thread.join(timeout=1)
        connection.close()
    assert _post(endpoint, {"query": "q", "documents": ["d"], "remaining": 1})[0] == 200


def test_heartbeat_refreshes_weights_in_existing_onnx_directory(endpoint_start):
    start, model = endpoint_start
    onnx = model / "onnx"
    onnx.mkdir(parents=True)
    (model / "tokenizer.json").write_bytes(b"synthetic tokenizer")
    endpoint = start(ready=False)

    def advertised(value):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if json.loads(endpoint.path.read_text(encoding="utf-8"))["rerank"] is value:
                return
            time.sleep(0.02)
        pytest.fail(f"rerank advertisement did not update to {value}")

    advertised(False)
    weights = onnx / "model.onnx"
    weights.write_bytes(b"synthetic weights")
    advertised(True)
    weights.unlink()
    advertised(False)


def test_resident_warm_starts_onnx_on_daemon_thread(endpoint_start, monkeypatch):
    start, model = endpoint_start
    endpoint = start()
    warm_entered = threading.Event()
    warm_release = threading.Event()
    warm_finished = threading.Event()
    calls = []

    def warm_model(model_dir):
        calls.append((model_dir, threading.current_thread().daemon))
        warm_entered.set()
        try:
            warm_release.wait(3)
        finally:
            warm_finished.set()

    monkeypatch.setattr(local_endpoint, "warm_local_reranker", warm_model, raising=False)
    monkeypatch.setattr(endpoint.kept, "warm", lambda: calls.append("vectors"))
    try:
        endpoint.warm()
        assert warm_entered.wait(2)
        assert not warm_finished.is_set()
        assert "vectors" in calls and (model, True) in calls
    finally:
        warm_release.set()
        if warm_entered.is_set():
            assert warm_finished.wait(2)


@pytest.fixture
def loopback(tmp_path):
    """Run a real loopback HTTP server and record the connection on each request."""
    token = "synthetic-loopback"
    state = SimpleNamespace(hello="valid", response_proof="valid", requests=[])

    def proof(*parts):
        return hmac.new(token.encode("utf-8"), "\x00".join(parts).encode("utf-8"), hashlib.sha256).hexdigest()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def do_POST(self):  # noqa: N802 - method is dispatched by the HTTP server
            nonce = self.headers.get("X-Scope-Recall-Nonce", "")
            signed = self.headers.get("X-Scope-Recall-Proof")
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state.requests.append((self.path, self.client_address, nonce, "Authorization" in self.headers))
            if self.path == "/hello":
                assert body == b"" and signed is None
                data, signature = b"{}", proof("hello", nonce)
                if state.hello == "timeout":
                    state.release.wait(2)
                    return
                if state.hello == "bad_proof":
                    signature = "0" * 64
            else:
                assert self.path == "/rerank"
                assert self.headers["Content-Type"] == "application/json"
                assert signed == proof("rerank", nonce, hashlib.sha256(body).hexdigest())
                payload = json.loads(body)
                assert payload["query"] == "查询" and payload["documents"] == ["合成文档"]
                assert 0 < payload["remaining"] <= 2
                data = json.dumps({"model": rerank.MODEL_ID, "scores": [0.75]}).encode("utf-8")
                signature = proof("rerank", nonce, hashlib.sha256(data).hexdigest())
                if state.response_proof == "invalid":
                    signature = "0" * 64
            self.send_response(200)
            if self.path == "/hello" and state.hello == "closed":
                self.send_header("Connection", "close")
                self.close_connection = True
            self.send_header("Content-Length", str(len(data)))
            if self.path == "/hello" or state.response_proof != "absent":
                self.send_header("X-Scope-Recall-Proof", signature)
            self.end_headers()
            self.wfile.write(data)

    class Server(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            # The client deliberately drops the socket when the challenge fails or expires.
            if not isinstance(sys.exc_info()[1], ConnectionError):
                super().handle_error(request, client_address)

    state.release = threading.Event()
    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        record = _endpoint_record(tmp_path / "test-endpoint.json", port=server.server_port)
        try:
            yield rerank.LoopbackRerankClient(record), state
        finally:
            state.release.set()
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("response_proof", ["valid", "invalid", "absent"])
def test_loopback_uses_challenge_and_signed_request_on_same_connection(loopback, response_proof):
    client, state = loopback
    state.response_proof = response_proof
    if response_proof == "invalid":
        with pytest.raises(rerank.LocalRerankerError, match="local_reranker_invalid_response"):
            client.score_pairs("查询", ["合成文档"], remaining_seconds=2)
    else:
        assert client.score_pairs("查询", ["合成文档"], remaining_seconds=2) == [0.75]
    hello, score = state.requests
    assert hello[0] == "/hello" and score[0] == "/rerank"
    assert hello[1] == score[1] and hello[2] != score[2]
    assert all(
        len(nonce) == 32 and len(bytes.fromhex(nonce)) == 16 and not bearer for _, _, nonce, bearer in state.requests
    )


@pytest.mark.parametrize("hello", ["bad_proof", "closed", "timeout"])
def test_loopback_sends_no_query_when_challenge_fails(loopback, hello):
    client, state = loopback
    state.hello = hello
    with pytest.raises(rerank.LocalRerankerError, match="local_reranker_endpoint_unproven"):
        client.score_pairs("查询", ["合成文档"], remaining_seconds=0.2)
    assert [(path, bearer) for path, _, _, bearer in state.requests] == [("/hello", False)]


@pytest.mark.parametrize("model_ready", [False, True])
def test_runtime_consumer_discovers_late_resident_without_onnx(loopback, monkeypatch, fake_runtime, model_ready):
    client, state = loopback
    process = rerank.probe_process(os.getpid())
    endpoint = client._endpoint(time.monotonic() + 2)
    client._path.unlink()
    data = client._path.parent / "store"
    model = rerank.resolve_shared_model_dir(data)
    if model_ready:
        _manual_model(model)
    assert rerank.is_model_ready(model) is model_ready
    monkeypatch.setattr(rerank, "probe_process", lambda _: process)
    monkeypatch.setattr(rerank, "library_endpoints_dir", lambda _: client._path.parent)
    monkeypatch.setattr(rerank, "find_spec", lambda name: pytest.fail(f"consumer inspected dependency {name}"))
    monkeypatch.setattr(rerank, "import_module", lambda name: pytest.fail(f"consumer imported dependency {name}"))
    scorer = rerank.make_runtime_local_scorer(data, allow_in_process=False)
    assert scorer is not None
    with pytest.raises(rerank.LocalRerankerError, match="endpoint_unavailable"):
        scorer("查询", ["合成文档"], 2)
    assert not state.requests
    _endpoint_record(client._path, pid=os.getpid() + 1, port=endpoint.port, resident=True, rerank=True)
    assert scorer("查询", ["合成文档"], 2) == [0.75]
    assert [path for path, *_ in state.requests] == ["/hello", "/rerank"]


def test_runtime_scorer_reuses_keep_alive_connection_and_toggles_owner(endpoint_start, monkeypatch):
    start, _model = endpoint_start
    assert rerank.is_in_process_owner() is False
    endpoint = start(resident=True, ready=True)
    assert rerank.is_in_process_owner() is True
    hello_calls = []
    real_hello = rerank.loopback_hello

    def count_hello(*args, **kwargs):
        hello_calls.append(1)
        return real_hello(*args, **kwargs)

    monkeypatch.setattr(rerank, "loopback_hello", count_hello)
    monkeypatch.setattr(rerank, "library_endpoints_dir", lambda _: endpoint.path.parent)
    real_pid = os.getpid()
    monkeypatch.setattr(rerank.os, "getpid", lambda: real_pid + 1)
    scorer = rerank.make_runtime_local_scorer(endpoint.home, allow_in_process=False)
    try:
        first = scorer("查询", ["甲", "乙"], 2.0)
        second = scorer("查询", ["甲", "乙"], 2.0)
        assert first == pytest.approx([0.119202922, 0.880797078])
        assert second == pytest.approx([0.119202922, 0.880797078])
        assert len(hello_calls) == 1
    finally:
        scorer.close()
        endpoint.stop()
    assert rerank.is_in_process_owner() is False
