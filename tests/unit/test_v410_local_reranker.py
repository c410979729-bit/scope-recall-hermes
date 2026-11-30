"""Exercise cache publication and session ownership with synthetic inputs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
from scope_recall.core.recall_gatekeeper import GatekeeperCandidate, GatekeeperRequest
from scope_recall.maintenance import cli, doctor
from scope_recall.maintenance.doctor_report import DoctorReport
from scope_recall.runtime import local_reranker as rerank
from scope_recall.runtime.instance import build_runtime_instance
from scope_recall.runtime.instance_config import RuntimeInstanceConfig

_FILES = {"tokenizer.json": b"synthetic tokenizer", "onnx/model.onnx": b"weights"}


def _pins():
    return {name: hashlib.sha256(data).hexdigest() for name, data in _FILES.items()}


@pytest.fixture(autouse=True)
def _isolated_cache_env(monkeypatch):
    monkeypatch.delenv("SCOPE_RECALL_MODEL_CACHE_DIR", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    monkeypatch.setattr(rerank.LocalOnnxReranker, "IDLE_SECONDS", 0.05)


def test_resolve_shared_model_dir(tmp_path, monkeypatch):
    local = tmp_path / "local"
    monkeypatch.setenv("XDG_CACHE_HOME", str(local))
    monkeypatch.setenv("HOME", str(local))
    monkeypatch.setenv("USERPROFILE", str(local))
    if sys.platform == "darwin":
        fallback = local / "Library" / "Caches"
    elif sys.platform == "win32":
        fallback = local / ".cache"
    else:
        fallback = local
    assert rerank.resolve_shared_model_dir() == fallback / "scope-recall" / "models" / rerank.MODEL_ID
    assert rerank.resolve_shared_model_dir(tmp_path / "shared") == tmp_path / "models" / rerank.MODEL_ID
    override = tmp_path / "override"
    monkeypatch.setenv("SCOPE_RECALL_MODEL_CACHE_DIR", str(override))
    assert rerank.resolve_shared_model_dir(tmp_path / "shared") == override
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError, match="invalid model_id"):
        rerank.resolve_shared_model_dir(model_id="../escape")


def test_cache_rejects_link_ancestors(tmp_path, monkeypatch):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "cache-link"
    if os.name == "nt":
        import_module("_winapi").CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        monkeypatch.setenv("SCOPE_RECALL_MODEL_CACHE_DIR", str(link / "model"))
        with pytest.raises(rerank.LocalRerankerError, match="local_reranker_unsafe_path"):
            rerank.resolve_shared_model_dir()
        with pytest.raises(rerank.LocalRerankerError, match="local_reranker_unsafe_path"):
            rerank.ensure_model_downloaded(link / "model")
        assert not list(outside.iterdir())
    finally:
        if os.name == "nt":
            link.rmdir()
        else:
            link.unlink()


def test_download_uses_mirror_and_publishes_verified_parts(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_ENDPOINT", "https://mirror.example/hf/")
    target = tmp_path / "models"
    urls, published = [], []
    replace = os.replace

    def urlopen(url, *, timeout):
        assert timeout > 0
        urls.append(url)
        data = next(data for name, data in _FILES.items() if url.endswith(f"/{name}"))
        return io.BytesIO(data)

    def replace_part(source, destination):
        # os.replace also serves background work outside the model cache.
        if not Path(destination).is_relative_to(target):
            replace(source, destination)
            return
        assert source.suffix == ".part"
        assert source.parent == destination.parent
        published.append(destination.relative_to(target).as_posix())
        if destination.name != "manifest.json":
            assert not rerank.is_model_ready(target)
        replace(source, destination)

    monkeypatch.setattr(rerank, "urlopen", urlopen)
    monkeypatch.setattr(rerank.os, "replace", replace_part)
    assert rerank.ensure_model_downloaded(target, expected_sha256=_pins()) == target
    base = f"https://mirror.example/hf/{rerank.MODEL_REPO}/resolve/{rerank._REVISION}"
    assert urls == [f"{base}/{name}" for name in _FILES]
    assert published == [*_FILES, "manifest.json"]
    assert rerank.is_model_ready(target, expected_sha256=_pins())
    manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["files"] == {name: {"sha256": _pins()[name], "size": len(data)} for name, data in _FILES.items()}
    rerank.ensure_model_downloaded(target, expected_sha256=_pins(), hf_endpoint="unused while cache is valid")
    assert len(urls) == 2
    assert not list(target.rglob("*.part"))


def test_bad_download_or_existing_digest_is_rejected(tmp_path, monkeypatch):
    target = tmp_path / "models"
    model = target / "onnx" / "model.onnx"
    pins = _pins()
    payloads = dict(_FILES, **{"onnx/model.onnx": b"damaged"})
    monkeypatch.setattr(
        rerank,
        "urlopen",
        lambda url, **_: io.BytesIO(next(data for name, data in payloads.items() if url.endswith(f"/{name}"))),
    )
    with pytest.raises(rerank.LocalRerankerError, match="checksum_mismatch"):
        rerank.ensure_model_downloaded(target, expected_sha256=pins)
    assert not model.exists()
    assert not list(target.rglob("*.part"))
    assert not rerank.is_model_ready(target)

    payloads.update(_FILES)
    rerank.ensure_model_downloaded(target, expected_sha256=pins)
    model.write_bytes(b"damaged")
    payloads["onnx/model.onnx"] = b"damaged"
    with pytest.raises(rerank.LocalRerankerError, match="checksum_mismatch"):
        rerank.ensure_model_downloaded(target, expected_sha256=pins)
    assert model.read_bytes() == b"damaged"
    payloads.update(_FILES)
    rerank.ensure_model_downloaded(target, expected_sha256=pins)
    assert model.read_bytes() == _FILES["onnx/model.onnx"]


def test_concurrent_background_and_explicit_warmup_share_download(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    urls = []

    def urlopen(url, **_):
        urls.append(url)
        entered.set()
        assert release.wait(3)
        return io.BytesIO(next(data for name, data in _FILES.items() if url.endswith(f"/{name}")))

    monkeypatch.setattr(rerank, "urlopen", urlopen)
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = rerank.trigger_background_warmup(tmp_path, expected_sha256=_pins())
        try:
            assert entered.wait(3)
            assert rerank.trigger_background_warmup(tmp_path, expected_sha256=_pins()) is future
            explicit = executor.submit(rerank.ensure_model_downloaded, tmp_path, expected_sha256=_pins())
            assert not rerank.is_model_ready(tmp_path)
        finally:
            release.set()
        assert explicit.result(timeout=3) == future.result(timeout=3) == tmp_path
    assert len(urls) == 2


@pytest.fixture
def fake_runtime(monkeypatch):
    np = pytest.importorskip("numpy")
    calls = SimpleNamespace(
        sessions=[], pairs=[], runs=[], truncation=[], load_release=None, run_entered=None, run_release=None, bert=False
    )

    class Session:
        def __init__(self, path, sess_options, providers):
            calls.sessions.append((path, sess_options, providers))
            if calls.load_release is not None:
                assert calls.load_release.wait(3)

        def get_inputs(self):
            inputs = [("input_ids", "tensor(int64)"), ("attention_mask", "tensor(int32)")]
            if calls.bert:
                inputs.append(("token_type_ids", "tensor(int64)"))
            return [SimpleNamespace(name=name, type=dtype) for name, dtype in inputs]

        def run(self, _outputs, inputs, options):
            calls.runs.append((inputs, options))
            if calls.run_entered is not None:
                calls.run_entered.set()
                assert calls.run_release.wait(3)
            return [np.linspace(-2.0, 2.0, len(inputs["input_ids"])).reshape(-1, 1)]

    class Tokenizer:
        padding = {"length": None}

        @classmethod
        def from_file(cls, path):
            assert path.endswith("tokenizer.json")
            return cls()

        def enable_truncation(self, *, max_length):
            calls.truncation.append(max_length)

        def num_special_tokens_to_add(self, *, is_pair):
            return 3 if is_pair else 2

        def encode_batch(self, pairs):
            calls.pairs.extend(pairs)
            return [SimpleNamespace(ids=[2, 3], attention_mask=[1, 1], type_ids=[0, 1]) for _ in pairs]

    def load(name):
        if name == "onnxruntime":
            return SimpleNamespace(
                SessionOptions=SimpleNamespace,
                InferenceSession=Session,
                RunOptions=SimpleNamespace,
                GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_ALL="all"),
            )
        if name == "tokenizers":
            return SimpleNamespace(Tokenizer=Tokenizer)
        return import_module(name)

    monkeypatch.setattr(rerank, "import_module", load)
    monkeypatch.setattr(rerank, "_available_memory_bytes", lambda: 2**30)
    monkeypatch.setattr(
        rerank, "_PINNED_FILES", _pins() | {"onnx/model.onnx": hashlib.sha256(b"synthetic weights").hexdigest()}
    )
    return calls


def _manual_model(directory, name="onnx/model.onnx"):
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic weights")
    (directory / "tokenizer.json").write_bytes(b"synthetic tokenizer")
    return path


def test_realtime_never_downloads_and_reports_missing_dependencies(tmp_path, monkeypatch, fake_runtime):
    def unexpected_download(*_args, **_kwargs):
        pytest.fail("the inference path attempted a download")

    monkeypatch.setattr(rerank, "ensure_model_downloaded", unexpected_download)
    monkeypatch.setattr(rerank, "trigger_background_warmup", unexpected_download)
    engine = rerank.LocalOnnxReranker.instance(tmp_path)
    with pytest.raises(rerank.LocalRerankerError, match="model_not_ready"):
        engine.score_pairs("query", ["doc"], remaining_seconds=2)
    assert not list(tmp_path.iterdir())

    _manual_model(tmp_path)
    monkeypatch.setattr(rerank, "_available_memory_bytes", lambda: 1)
    with pytest.raises(rerank.LocalRerankerError, match="low_memory"):
        engine.score_pairs("query", ["doc"], remaining_seconds=2)
    assert not fake_runtime.sessions

    def missing(name):
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(rerank, "import_module", missing)
    with pytest.raises(rerank.LocalRerankerError, match="local_reranker_deps_missing"):
        engine.score_pairs("query", ["doc"], remaining_seconds=2)


@pytest.mark.parametrize("bert", [False, True])
def test_scores_follow_onnx_input_signatures(tmp_path, fake_runtime, bert):
    fake_runtime.bert = bert
    model = _manual_model(tmp_path, "model.onnx" if bert else "onnx/model_int8.onnx")
    engine = rerank.LocalOnnxReranker.instance(
        tmp_path,
        max_threads=8,
        expected_sha256={model.relative_to(tmp_path).as_posix(): hashlib.sha256(model.read_bytes()).hexdigest()},
    )
    scores = engine.score_pairs("查询", ["甲", "乙"], remaining_seconds=2, max_length=128)
    assert scores == pytest.approx([0.119202922, 0.880797078])
    path, session_options, providers = fake_runtime.sessions[0]
    assert path == str(model)
    assert session_options.intra_op_num_threads == 8
    assert session_options.inter_op_num_threads == 1
    assert session_options.graph_optimization_level == "all"
    assert providers == ["CPUExecutionProvider"]
    assert fake_runtime.truncation == [512, 128]
    assert fake_runtime.pairs == [("查询", "甲"), ("查询", "乙")]
    inputs, _options = fake_runtime.runs[0]
    assert set(inputs) == {"input_ids", "attention_mask", *(["token_type_ids"] if bert else [])}
    assert str(inputs["attention_mask"].dtype) == "int32"
    if bert:
        assert inputs["token_type_ids"].tolist() == [[0, 1], [0, 1]]


def test_length_bucketed_scores_match_individual_scores(tmp_path, monkeypatch, fake_runtime):
    _manual_model(tmp_path)
    engine = rerank.LocalOnnxReranker.instance(tmp_path)
    documents = ["x" * length for length in (600, 75, 91, 63, 109, 670, 98, 84, 71, 104, 116, 79, 120, 67, 101, 88)]
    batches = []

    def score_batch(_model, _query, docs, _options, _deadline):
        batches.append(list(docs))
        return [len(doc) / 1000 for doc in docs]

    monkeypatch.setattr(rerank, "_score_batch", score_batch)
    individual = [engine.score_pairs("q", [doc], remaining_seconds=2)[0] for doc in documents]
    batches.clear()
    assert engine.score_pairs("q", documents, remaining_seconds=2) == individual
    assert [len(batch) for batch in batches] == [4, 4, 4, 4]
    assert [doc for batch in batches for doc in batch] == sorted(documents, key=len)
    assert fake_runtime.sessions[0][1].intra_op_num_threads == min(8, max(1, os.cpu_count() or 4))


def test_warm_session_is_reused_by_runtime_scorer(tmp_path, monkeypatch, fake_runtime):
    model = rerank.resolve_shared_model_dir(tmp_path / "store")
    _manual_model(model)
    monkeypatch.setattr(rerank, "find_spec", lambda _: object())
    monkeypatch.setattr(rerank.LocalOnnxReranker, "IDLE_SECONDS", 2)
    assert rerank.warm_local_reranker(model)
    assert len(fake_runtime.sessions) == 1 and not fake_runtime.runs
    assert rerank.LocalOnnxReranker.instance(model)._idle_timer is not None
    scorer = rerank.make_runtime_local_scorer(tmp_path / "store")
    assert scorer is not None
    assert scorer("q", ["doc"], 2) == pytest.approx([0.119202922])
    assert fake_runtime.truncation == [512, 384]
    assert len(fake_runtime.sessions) == 1


def test_warm_can_retry_after_busy_slot_or_missing_assets(tmp_path, fake_runtime):
    engine = rerank.LocalOnnxReranker.instance(tmp_path)
    with engine._slot:
        assert not rerank.warm_local_reranker(tmp_path, timeout_seconds=0.01)
    assert not rerank.warm_local_reranker(tmp_path)
    assert not fake_runtime.sessions
    _manual_model(tmp_path)
    assert rerank.warm_local_reranker(tmp_path)
    assert len(fake_runtime.sessions) == 1


def test_singleton_reuses_then_unloads_its_idle_session(tmp_path, fake_runtime):
    _manual_model(tmp_path)
    engine = rerank.LocalOnnxReranker.instance(tmp_path, max_threads=2)
    assert engine is rerank.LocalOnnxReranker.instance(tmp_path / ".", max_threads=2)
    assert engine is not rerank.LocalOnnxReranker.instance(tmp_path, max_threads=3)
    for _ in range(2):
        engine.score_pairs("q", ["doc"], remaining_seconds=2)
    assert len(fake_runtime.sessions) == 1
    deadline = time.monotonic() + 2
    while engine._loaded is not None and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine._loaded is None
    engine.score_pairs("q", ["doc"], remaining_seconds=2)
    assert len(fake_runtime.sessions) == 2


def test_deadline_returns_during_native_run_without_starting_a_second_session(tmp_path, fake_runtime):
    _manual_model(tmp_path)
    engine = rerank.LocalOnnxReranker.instance(tmp_path)
    engine.score_pairs("q", ["doc"], remaining_seconds=2)
    fake_runtime.run_entered, fake_runtime.run_release = threading.Event(), threading.Event()
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError, match="local_reranker_timeout"):
            engine.score_pairs("q", ["doc"], remaining_seconds=0.12)
        assert time.monotonic() - started < 0.8
        assert fake_runtime.run_entered.is_set()
        assert fake_runtime.runs[-1][1].terminate is True
        with pytest.raises(TimeoutError, match="local_reranker_timeout"):
            engine.score_pairs("q", ["other"], remaining_seconds=0.03)
        assert len(fake_runtime.sessions) == 1
        assert len(fake_runtime.runs) == 2
    finally:
        fake_runtime.run_release.set()


def test_cold_load_survives_a_short_caller_deadline(tmp_path, fake_runtime):
    _manual_model(tmp_path)
    fake_runtime.load_release = threading.Event()
    engine = rerank.LocalOnnxReranker.instance(tmp_path)
    try:
        with pytest.raises(TimeoutError, match="local_reranker_timeout"):
            engine.score_pairs("q", ["first"], remaining_seconds=0.15)
    finally:
        fake_runtime.load_release.set()
    assert engine.score_pairs("q", ["second"], remaining_seconds=2) == pytest.approx([0.119202922])
    assert len(fake_runtime.sessions) == 1
    assert fake_runtime.pairs == [("q", "second")]


def _runtime_config(directory, *, installation_kind="shared", session_id="resident"):
    return {
        "binding": {
            "agent_id": "demo",
            "installation_id": "install",
            "data_directory": str(directory),
            "scope_ids": ["demo"],
            "test_mode": True,
            "installation_kind": installation_kind,
        },
        "session_id": session_id,
        "allowed_scope_ids": ["demo"],
    }


@pytest.mark.parametrize("selection", ["--data-dir", "--data-directory", "--config"])
def test_doctor_is_advisory_and_cli_picks_shared_cache(tmp_path, monkeypatch, capsys, selection):
    shared = tmp_path / "shared"
    report = DoctorReport(host="codex", status="ok")
    monkeypatch.setattr(rerank, "find_spec", lambda _name: None)
    doctor._check_local_reranker(report, shared)
    assert report.status == "ok"
    assert report.capability_gaps == []
    assert report.checks[-1] == {
        "name": "local_reranker",
        "result": "skipped",
        "detail": "local_reranker_deps_missing",
    }
    assert not list(tmp_path.iterdir())

    monkeypatch.setattr(rerank, "_PINNED_FILES", _pins())
    urls = []

    def urlopen(url, **_):
        urls.append(url)
        return io.BytesIO(next(data for name, data in _FILES.items() if url.endswith(f"/{name}")))

    monkeypatch.setattr(rerank, "urlopen", urlopen)
    monkeypatch.setenv("HF_ENDPOINT", "https://unused.example/")
    selected = shared
    if selection == "--config":
        selected = tmp_path / "runtime-config.json"
        selected.write_text(json.dumps(_runtime_config(shared)), encoding="utf-8")
    assert cli.main(["warmup-reranker", selection, str(selected), "--hf-endpoint", "https://cli.example/"]) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt == {"status": "ok", "model": "hs-rerank-1", "model_dir": str(tmp_path / "models" / "hs-rerank-1")}
    assert all(url.startswith("https://cli.example/") for url in urls)
    assert rerank.is_model_ready(rerank.resolve_shared_model_dir(shared))
    monkeypatch.setattr(rerank, "find_spec", lambda _: object())
    doctor._check_local_reranker(report, shared)
    assert report.checks[-1] == {"name": "local_reranker", "result": "ok", "detail": "ready"}


@pytest.mark.parametrize(
    ("kind", "session", "owns_model"),
    [
        ("shared", "resident:main", True),
        ("shared", "remote_server:entry", False),
        ("shared", "hermes-resident:entry", False),
        ("shared", "hook:one-shot", False),
        ("shared", "worker:flush", False),
        ("local", "hook:one-shot", True),
    ],
)
def test_runtime_only_designated_process_can_use_shared_model(
    tmp_path, monkeypatch, fake_runtime, kind, session, owns_model
):
    data = tmp_path / "store"
    _manual_model(rerank.resolve_shared_model_dir(data))
    monkeypatch.setattr(rerank, "find_spec", lambda _: object())
    config = RuntimeInstanceConfig.from_mapping(_runtime_config(data, installation_kind=kind, session_id=session))
    instance = build_runtime_instance(replace(config, auxiliary=None))
    try:
        gatekeeper = instance.core.gatekeeper
        assert gatekeeper is not None
        candidate = GatekeeperCandidate(0, ("claim", "demo", 1), "claim", "human_direct", "current", "", "doc", True)
        request = GatekeeperRequest("q", (), (candidate,))
        assert not fake_runtime.sessions
        verdict = gatekeeper.evaluate(request, remaining_seconds=2)
        assert verdict.backend == ("local_onnx" if owns_model else "clue_fallback")
        assert len(fake_runtime.sessions) == int(owns_model)
    finally:
        instance.close()


def test_readiness_and_load_verify_pins_without_trusting_manifest(tmp_path, monkeypatch, fake_runtime):
    model = _manual_model(tmp_path)
    monkeypatch.setattr(rerank, "find_spec", lambda _: object())
    calls = []
    digest = rerank._file_digest

    def record_digest(path, deadline):
        calls.append(path)
        return digest(path, deadline)

    monkeypatch.setattr(rerank, "_file_digest", record_digest)
    assert rerank.is_model_ready(tmp_path)  # Correct assets can be provisioned without a manifest.
    assert rerank.local_reranker_status(tmp_path) == "ready"
    rerank.LocalOnnxReranker.instance(tmp_path).score_pairs("q", ["d"], remaining_seconds=2)
    assert calls == [tmp_path / "tokenizer.json", model]

    old_stat = model.stat()
    changed = b"forged weights!!!"
    assert len(changed) == old_stat.st_size
    model.write_bytes(changed)
    os.utime(model, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 2_000_000_000))
    assert not rerank.is_model_ready(tmp_path)
    files = {
        name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        for name, data in (_FILES | {"onnx/model.onnx": changed}).items()
    }
    (tmp_path / "manifest.json").write_text(json.dumps({"model": rerank.MODEL_REPO, "files": files}), encoding="utf-8")
    assert rerank.local_reranker_status(tmp_path) == "local_reranker_model_not_ready"
    with pytest.raises(rerank.LocalRerankerError, match="checksum_mismatch"):
        rerank.LocalOnnxReranker.instance(tmp_path, max_threads=2).score_pairs("q", ["d"], remaining_seconds=2)
    assert len(fake_runtime.sessions) == 1
    custom = {name: item["sha256"] for name, item in files.items()}
    assert rerank.is_model_ready(tmp_path, expected_sha256=custom)
    rerank.LocalOnnxReranker.instance(tmp_path, expected_sha256=custom).score_pairs("q", ["d"], remaining_seconds=2)
    assert len(fake_runtime.sessions) == 2


def _endpoint_record(path, **flags):
    state = rerank.probe_process(os.getpid())
    path.write_text(
        json.dumps(
            {
                "port": 3456,
                "pid": os.getpid(),
                "start": state.start_token,
                "token": "synthetic-loopback",
                **flags,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_endpoint_directory_only_selects_ready_resident(tmp_path, monkeypatch):
    ordinary = _endpoint_record(tmp_path / "ordinary.json", rerank=True)
    unready = _endpoint_record(tmp_path / "unready.json", resident=True, rerank=False)
    legacy = _endpoint_record(tmp_path / "legacy.json", resident=True)
    resident = _endpoint_record(tmp_path / "ready.json", resident=True, rerank=True, port=4321)
    assert rerank.LoopbackRerankClient(ordinary)._endpoint(time.monotonic() + 2).port == 3456
    assert rerank.LoopbackRerankClient(legacy)._endpoint(time.monotonic() + 2).port == 3456
    with pytest.raises(rerank.LocalRerankerError, match="endpoint_unavailable"):
        rerank.LoopbackRerankClient(unready)._endpoint(time.monotonic() + 2)
    assert rerank.LoopbackRerankClient(tmp_path)._endpoint(time.monotonic() + 2).port == 4321
    resident.unlink()
    foreign_pid = os.getpid() + 1
    state = rerank.probe_process(os.getpid())
    _endpoint_record(ordinary, pid=foreign_pid, rerank=True)
    monkeypatch.setattr(rerank, "probe_process", lambda _: state)
    monkeypatch.setattr(rerank, "library_endpoints_dir", lambda _: tmp_path)
    scorer = rerank.make_runtime_local_scorer(tmp_path, allow_in_process=False)
    assert scorer is not None
    with pytest.raises(rerank.LocalRerankerError, match="endpoint_unavailable"):
        scorer("q", ["doc"], 2)

    # Platforms without a process start token (e.g. macOS) accept a null start token
    # while rejecting mismatched non-null strings; platforms with a token reject null records.
    from scope_recall.runtime.process_probe import ProcessState

    null_token = _endpoint_record(tmp_path / "null-token.json", resident=True, rerank=True, port=4322, start=None)
    forged_token = _endpoint_record(tmp_path / "forged.json", resident=True, rerank=True, port=4323, start="forged")
    monkeypatch.setattr(rerank, "probe_process", lambda pid: ProcessState(pid=pid, running=True, start_token=None))
    assert rerank.LoopbackRerankClient(null_token)._endpoint(time.monotonic() + 2).port == 4322
    with pytest.raises(rerank.LocalRerankerError, match="endpoint_unavailable"):
        rerank.LoopbackRerankClient(forged_token)._endpoint(time.monotonic() + 2)
    monkeypatch.setattr(rerank, "probe_process", lambda pid: ProcessState(pid=pid, running=True, start_token="live-1"))
    with pytest.raises(rerank.LocalRerankerError, match="endpoint_unavailable"):
        rerank.LoopbackRerankClient(null_token)._endpoint(time.monotonic() + 2)


def test_shared_consumer_switches_dynamically_without_hashing_model_files(tmp_path, monkeypatch):
    from scope_recall.contracts import InstanceBinding
    from scope_recall.runtime.instance import build_runtime_instance
    from scope_recall.runtime.instance_config import RuntimeInstanceConfig
    from scope_recall.runtime.process_probe import ProcessState

    endpoints = tmp_path / "endpoints"
    endpoints.mkdir()
    model_dir = tmp_path / "models" / "hs-rerank-1"
    monkeypatch.setattr(rerank, "library_endpoints_dir", lambda _: endpoints)
    monkeypatch.setattr(rerank, "resolve_shared_model_dir", lambda _=None: model_dir)
    monkeypatch.setattr(
        rerank,
        "_asset_digest",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("consumer availability check must not SHA-256 hash")),
    )

    binding = InstanceBinding(
        "TEST-agent",
        "TEST-install",
        tmp_path / "data",
        frozenset({"TEST-scope"}),
        True,
        installation_kind="shared",
    )
    instance = build_runtime_instance(
        RuntimeInstanceConfig(binding=binding, session_id="hook:TEST", allowed_scope_ids=binding.scope_ids)
    )
    try:
        pipeline = instance.core.recall_pipeline
        assert pipeline.gatekeeper is not None
        assert pipeline.gatekeeper.is_unprovisioned_auto is True
        assert pipeline._effective_gatekeeper is None

        # Once a resident advertises itself, the same consumer switches without restart.
        monkeypatch.setattr(
            rerank, "probe_process", lambda pid: ProcessState(pid=pid, running=True, start_token="tok-live")
        )
        _endpoint_record(
            endpoints / "resident.json", resident=True, rerank=True, port=4329, pid=999999, start="tok-live"
        )
        assert pipeline.gatekeeper.is_unprovisioned_auto is False
        assert pipeline._effective_gatekeeper is pipeline.gatekeeper

        # Removing the resident while model files exist on disk keeps fail-closed gating without hashing.
        (endpoints / "resident.json").unlink()
        (model_dir / "onnx").mkdir(parents=True)
        (model_dir / "tokenizer.json").write_bytes(b"{}")
        (model_dir / "onnx" / "model.onnx").write_bytes(b"onnx")
        assert pipeline.gatekeeper.is_unprovisioned_auto is False
        assert pipeline._effective_gatekeeper is pipeline.gatekeeper
    finally:
        instance.close()


def test_composite_gatekeeper_falls_through_when_consumer_resident_is_offline(tmp_path, monkeypatch):
    from scope_recall.runtime.rerank_models import CompositeGatekeeper, HttpRerankAdapter, RerankRouteConfig

    monkeypatch.setattr(rerank, "library_endpoints_dir", lambda _: tmp_path)
    scorer = rerank.make_runtime_local_scorer(tmp_path, allow_in_process=False)
    assert scorer is not None

    class _FakeTransport:
        def post(self, _url, *, body, headers, timeout_seconds, max_response_bytes):
            return 200, b'{"results":[{"index":0,"relevance_score":0.91}]}'

    cloud = HttpRerankAdapter(
        RerankRouteConfig(model="rerank-v1", endpoint="https://rerank.example/v1/rerank", min_score=0.5),
        transport=_FakeTransport(),
    )
    gate = CompositeGatekeeper(mode="auto", local_scorer=scorer, cloud_reranker=cloud)
    cand = GatekeeperCandidate(0, ("claim", "c1", 1), "claim", "human_direct", "current", "", "doc", True)
    verdict = gate.evaluate(GatekeeperRequest("q", (), (cand,)), remaining_seconds=2.0)
    assert verdict.backend == "cloud_rerank"
    assert verdict.kept_keys == (("claim", "c1", 1),)
