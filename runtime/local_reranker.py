"""Manage shared model assets and serve deadline-bounded local cross-encoder scores."""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import http.client
import json
import math
import os
import secrets
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

from ..core.file_lock import advisory_file_lock
from ..core.retained_artifacts import is_link_reparse as _is_link_reparse
from ..core.retained_artifacts import is_macos_system_symlink as _is_macos_system_symlink
from .process_probe import probe_process

MODEL_ID = "hs-rerank-1"
MODEL_REPO = "hindsight-ai/hs-rerank-1"
_REVISION = "6bc7caf42bfcd5873ed76309cd0785cb1f550f51"
_TOKENIZER = "tokenizer.json"
_MODEL_FILES = ("onnx/model_int8.onnx", "onnx/model_quantized.onnx", "onnx/model.onnx", "model.onnx")
_DEFAULT_MODEL_FILE = "onnx/model.onnx"
# Both artifacts are published as LFS objects. The hashes apply to every mirror of the pinned revision.
_PINNED_FILES = {
    _TOKENIZER: "609d8f4c067cd3950f88594c5a802616cea245823836ef5848ee4fc40aab5b6f",
    _DEFAULT_MODEL_FILE: "c866580692c6bf274b11ca622db4329f4cbfd6f08f96af964badc31d748ef243",
}
_MANIFEST = "manifest.json"
_DOWNLOAD_LOCK = ".download.lock"
_CHUNK_BYTES = 1024 * 1024
_MIN_AVAILABLE_BYTES = 768 * 1024 * 1024
_COLD_LOAD_SECONDS = 30.0
_BATCH_SIZE = 4
_DEFAULT_MAX_THREADS = min(8, max(1, os.cpu_count() or 4))
_GATEKEEPER_MAX_LENGTH = 384
_OPTIONAL_DEPS = ("onnxruntime", "tokenizers")
_LOOPBACK = "127.0.0.1"
NONCE_HEADER = "X-Scope-Recall-Nonce"
PROOF_HEADER = "X-Scope-Recall-Proof"
KEEP_ALIVE_HEADER = "X-Scope-Recall-KeepAlive"
# Leave time for a resident serving concurrent recalls to schedule the handshake.
PROOF_SECONDS = 1.5
RERANK_MAX_SECONDS = 30.0
_MAX_HELLO_BYTES = 512
_KEEP_ALIVE_IDLE_SECONDS = 15.0
_ENDPOINT_CACHE_TTL_SECONDS = 5.0
_asset_digests: dict[Path, tuple[int, int, str]] = {}


class LocalRerankerError(RuntimeError):
    """Report a stable failure code without model source URLs or request text."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _safe_path(path: Path) -> Path:
    """Refuse links and Windows mount/symlink reparse points, including ancestors of a missing path."""
    path = Path(os.path.abspath(path.expanduser()))
    for part in (*reversed(path.parents), path):
        try:
            info = part.lstat()
        except FileNotFoundError:
            break
        if _is_link_reparse(info) and not (part != path and _is_macos_system_symlink(part)):
            raise LocalRerankerError("local_reranker_unsafe_path")
    return path.resolve()


def resolve_shared_model_dir(data_directory: Path | None = None, model_id: str = MODEL_ID) -> Path:
    """Resolve the model directory from an override, library sibling, or the user cache without creating it."""
    if Path(model_id).name != model_id or model_id in {"", ".", ".."} or any(c in model_id for c in "/\\:"):
        raise ValueError("invalid model_id")
    override = os.environ.get("SCOPE_RECALL_MODEL_CACHE_DIR")
    if override:
        return _safe_path(Path(override))
    if data_directory is not None:
        return _safe_path(_safe_path(data_directory).parent / "models" / model_id)
    if sys.platform == "win32":
        cache = Path.home() / ".cache"
    elif sys.platform == "darwin":
        cache = Path.home() / "Library" / "Caches"
    else:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return _safe_path(cache / "scope-recall" / "models" / model_id)


def _digest(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _read_json(path: Path, limit: int = 16384) -> dict[str, Any]:
    if not 0 < _file_size(path) <= limit:
        raise ValueError("invalid control record size")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("control record too large")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("control record must be an object")
    return result


def _file_size(path: Path) -> int:
    info = _safe_path(path).stat()
    return info.st_size if stat.S_ISREG(info.st_mode) else 0


def is_model_ready(target_dir: Path, *, expected_sha256: Mapping[str, str] | None = None) -> bool:
    """Verify local assets against trusted pins without writes, downloads or ONNX imports."""
    try:
        _verify_model_files(target_dir, expected_sha256, _deadline(_COLD_LOAD_SECONDS))
    except (OSError, ValueError, LocalRerankerError):
        return False
    return True


def local_reranker_status(target_dir: Path, *, expected_sha256: Mapping[str, str] | None = None) -> str:
    """Report optional dependency and file availability without importing extensions or opening a session."""
    if any(find_spec(name) is None for name in _OPTIONAL_DEPS):
        return "local_reranker_deps_missing"
    return "ready" if is_model_ready(target_dir, expected_sha256=expected_sha256) else "local_reranker_model_not_ready"


def local_reranker_quick_status(target_dir: Path, *, expected_sha256: Mapping[str, str] | None = None) -> str:
    """Fast read-only readiness probe for CLI diagnostics without re-hashing multi-hundred-MB ONNX files.

    Runtime model loading (``LocalOnnxReranker``) and ``is_model_ready`` still enforce full SHA-256 verification.
    """
    if any(find_spec(name) is None for name in _OPTIONAL_DEPS):
        return "local_reranker_deps_missing"
    try:
        pins = _model_pins(expected_sha256)
        for name in pins:
            info = _safe_path(target_dir / name).stat()
            if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
                return "local_reranker_model_not_ready"
    except (OSError, ValueError, LocalRerankerError):
        return "local_reranker_model_not_ready"
    return "ready"


def _deadline(seconds: float) -> float:
    if seconds <= 0:
        raise TimeoutError("local_reranker_timeout")
    if not 0 < seconds < threading.TIMEOUT_MAX:
        raise ValueError("reranker budget must be positive and finite")
    return time.monotonic() + seconds


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("local_reranker_timeout")
    return remaining


def _file_digest(path: Path, deadline: float) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    with _safe_path(path).open("rb") as stream:
        while chunk := stream.read(_CHUNK_BYTES):
            _remaining(deadline)
            size += len(chunk)
            digest.update(chunk)
    return size, digest.hexdigest()


def _asset_digest(path: Path, deadline: float) -> tuple[int, str]:
    """Reuse a digest only for an unchanged file at the same resolved path."""
    _remaining(deadline)
    path = _safe_path(path)
    before = path.stat()
    if not stat.S_ISREG(before.st_mode) or before.st_size == 0:
        return 0, ""
    stamp = before.st_mtime_ns, before.st_size
    cached = _asset_digests.get(path)
    if cached is not None and cached[:2] == stamp:
        return before.st_size, cached[2]
    size, digest = _file_digest(path, deadline)
    after = path.stat()
    if size != before.st_size or (after.st_mtime_ns, after.st_size) != stamp:
        raise LocalRerankerError("local_reranker_checksum_mismatch")
    _asset_digests[path] = (after.st_mtime_ns, size, digest)
    return size, digest


def _model_pins(expected: Mapping[str, str] | None) -> dict[str, str]:
    if expected is None:
        return dict(_PINNED_FILES)
    if any(not isinstance(sha, str) for sha in expected.values()):
        raise ValueError("invalid reranker SHA-256 pins")
    pins = {name: sha.lower() for name, sha in expected.items()}
    variants = [name for name in _MODEL_FILES if name in pins]
    if len(variants) > 1 or any(
        name not in (*_MODEL_FILES, _TOKENIZER) or not _digest(sha) for name, sha in pins.items()
    ):
        raise ValueError("invalid reranker SHA-256 pins")
    model = variants[0] if variants else _DEFAULT_MODEL_FILE
    return {_TOKENIZER: pins.get(_TOKENIZER, _PINNED_FILES[_TOKENIZER]), model: pins.get(model) or _PINNED_FILES[model]}


def _verify_model_files(target: Path, expected: Mapping[str, str] | None, deadline: float) -> str:
    """Return the verified ONNX filename. The downloadable manifest has no authority over the pins."""
    pins = _model_pins(expected)
    for name, digest in pins.items():
        try:
            size, actual = _asset_digest(target / name, deadline)
        except FileNotFoundError:
            raise LocalRerankerError("local_reranker_model_not_ready") from None
        if not size:
            raise LocalRerankerError("local_reranker_model_not_ready")
        if actual != digest:
            raise LocalRerankerError("local_reranker_checksum_mismatch")
    return next(name for name in pins if name != _TOKENIZER)


def _download_base(hf_endpoint: str | None) -> str:
    endpoint = (hf_endpoint or os.environ.get("HF_ENDPOINT", "https://huggingface.co")).rstrip("/")
    parsed = urlsplit(endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
        raise ValueError("invalid Hugging Face endpoint")
    if parsed.query or parsed.fragment:
        raise ValueError("invalid Hugging Face endpoint")
    return f"{endpoint}/{MODEL_REPO}/resolve/{_REVISION}"


def _download_file(url: str, path: Path, expected: str, deadline: float) -> int:
    """Hash the incoming bytes before publishing a complete file on the same filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    digest = hashlib.sha256()
    size = 0
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False
        ) as file:
            pending = Path(file.name)
            with urlopen(url, timeout=_remaining(deadline)) as response:
                while chunk := response.read1(_CHUNK_BYTES):
                    _remaining(deadline)
                    file.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
        if size == 0 or digest.hexdigest() != expected:
            raise LocalRerankerError("local_reranker_checksum_mismatch")
        os.replace(pending, _safe_path(path))
        return size
    except TimeoutError:
        raise
    except (OSError, http.client.HTTPException) as exc:
        raise LocalRerankerError("local_reranker_download_failed") from exc
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _publish_manifest(target: Path, files: dict[str, dict[str, int | str]]) -> None:
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=target, prefix=".manifest.", suffix=".part", delete=False) as file:
            pending = Path(file.name)
            file.write(json.dumps({"model": MODEL_REPO, "files": files}, sort_keys=True).encode("utf-8"))
        os.replace(pending, _safe_path(target / _MANIFEST))
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def _ensure_files(target: Path, pins: dict[str, str], hf_endpoint: str | None, deadline: float) -> None:
    files: dict[str, dict[str, int | str]] = {}
    for name, expected in pins.items():
        path = _safe_path(target / name)
        try:
            size, sha = _asset_digest(path, deadline)
        except FileNotFoundError:
            size, sha = 0, ""
        if not size or sha != expected:
            size = _download_file(f"{_download_base(hf_endpoint)}/{name}", path, expected, deadline)
        files[name] = {"size": size, "sha256": expected}
    try:
        manifest = _read_json(target / _MANIFEST)
        if manifest.get("model") == MODEL_REPO and manifest.get("files") == files:
            return
    except (FileNotFoundError, ValueError, RecursionError):
        pass
    _publish_manifest(target, files)


def ensure_model_downloaded(
    target_dir: Path,
    *,
    hf_endpoint: str | None = None,
    expected_sha256: Mapping[str, str] | None = None,
    timeout_seconds: float = 180.0,
) -> Path:
    """Download or verify both pinned assets under the shared cache's cross-process lock."""
    deadline = _deadline(timeout_seconds)
    target = _safe_path(target_dir)
    pins = _model_pins(expected_sha256)
    with advisory_file_lock(_safe_path(target / _DOWNLOAD_LOCK), timeout_seconds=_remaining(deadline)):
        _ensure_files(target, pins, hf_endpoint, deadline)
    return target


_warmups: dict[Path, Future[Path]] = {}
_warmups_lock = threading.Lock()


def trigger_background_warmup(
    target_dir: Path | None = None,
    *,
    hf_endpoint: str | None = None,
    expected_sha256: Mapping[str, str] | None = None,
    timeout_seconds: float = 180.0,
) -> Future[Path]:
    """Verify or download on a daemon thread. Concurrent requests for the same cache share its result."""
    target = resolve_shared_model_dir() if target_dir is None else _safe_path(target_dir)
    with _warmups_lock:
        if target in _warmups:
            return _warmups[target]
        future: Future[Path] = Future()
        _warmups[target] = future

    def warm() -> None:
        try:
            if future.set_running_or_notify_cancel():
                future.set_result(
                    ensure_model_downloaded(
                        target,
                        hf_endpoint=hf_endpoint,
                        expected_sha256=expected_sha256,
                        timeout_seconds=timeout_seconds,
                    )
                )
        except Exception as exc:  # noqa: BLE001 - a caller awaiting the future must receive any worker failure
            future.set_exception(exc)
        finally:
            with _warmups_lock:
                _warmups.pop(target, None)

    try:
        threading.Thread(target=warm, name="scope-recall-reranker-warmup", daemon=True).start()
    except RuntimeError as exc:
        with _warmups_lock:
            _warmups.pop(target, None)
        future.set_exception(exc)
    return future


def _windows_available_bytes() -> int:
    if sys.platform != "win32":
        return 0

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (name, ctypes.c_uint64)
            for name in ("physical", "available", "page_file", "page_free", "virtual", "virtual_free", "extended")
        ]

    status = MemoryStatus()
    status.size = ctypes.sizeof(status)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    return int(status.available) if kernel.GlobalMemoryStatusEx(ctypes.byref(status)) else 0


def _available_memory_bytes() -> int:
    """Read available RAM using native OS counters without loading optional packages."""
    try:
        if sys.platform == "win32":
            return _windows_available_bytes()
        if sys.platform.startswith("linux"):
            with Path("/proc/meminfo").open(encoding="ascii") as stream:
                return next((int(row.split()[1]) * 1024 for row in stream if row.startswith("MemAvailable:")), 0)
        if sys.platform == "darwin":
            rows = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=1.0).splitlines()
            pages = sum(
                int(row.split(":")[1].strip().rstrip("."))
                for row in rows
                if row.startswith(("Pages free:", "Pages inactive:", "Pages speculative:"))
            )
            return pages * os.sysconf("SC_PAGE_SIZE")
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError, subprocess.SubprocessError):
        return 0


@dataclass
class _LoadedModel:
    session: Any
    tokenizer: Any
    inputs: tuple[tuple[str, str], ...]
    run_options: Any
    np: Any = None


def _load_model(
    model_dir: Path, max_threads: int, deadline: float, *, expected_sha256: Mapping[str, str] | None = None
) -> _LoadedModel:
    try:
        ort, tokenizers = (import_module(name) for name in _OPTIONAL_DEPS)
    except (ImportError, OSError) as exc:
        raise LocalRerankerError("local_reranker_deps_missing") from exc
    name = _verify_model_files(model_dir, expected_sha256, deadline)
    if _available_memory_bytes() < _MIN_AVAILABLE_BYTES:
        raise LocalRerankerError("local_reranker_low_memory")
    _remaining(deadline)
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(max_threads, 8)
    options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = True
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(_safe_path(model_dir / name)), sess_options=options, providers=["CPUExecutionProvider"]
    )
    _remaining(deadline)
    tokenizer = tokenizers.Tokenizer.from_file(str(_safe_path(model_dir / _TOKENIZER)))
    tokenizer.enable_truncation(max_length=512)
    if tokenizer.padding is None:
        for token in ("[PAD]", "<pad>"):
            pad_id = tokenizer.token_to_id(token)
            if pad_id is not None:
                tokenizer.enable_padding(pad_id=pad_id, pad_token=token)
                break
        else:
            raise LocalRerankerError("local_reranker_missing_padding")
    # Fixed-length padding from a tokenizer export would inflate every request; preserve its pad token and side.
    padding = tokenizer.padding
    if padding is not None and padding.get("length") is not None:
        tokenizer.enable_padding(**{**padding, "length": None})
    inputs = tuple((item.name, item.type) for item in session.get_inputs())
    return _LoadedModel(session, tokenizer, inputs, ort.RunOptions, import_module("numpy"))


def _sigmoid(logit: float) -> float:
    if logit >= 0:
        return 1.0 / (1.0 + math.exp(-logit))
    exp = math.exp(logit)
    return exp / (1.0 + exp)


def _score_batch(model: _LoadedModel, query: str, docs: Sequence[str], options: Any, deadline: float) -> list[float]:
    _remaining(deadline)
    np = model.np if model.np is not None else import_module("numpy")
    pairs = [(query, document) for document in docs]
    encoded = model.tokenizer.encode_batch(pairs)
    fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
    dtypes = {"tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_}
    inputs = {
        name: np.asarray([getattr(item, fields[name]) for item in encoded], dtype=dtypes[dtype])
        for name, dtype in model.inputs
    }
    _remaining(deadline)
    logits = np.asarray(model.session.run(None, inputs, options)[0])
    if logits.shape not in {(len(docs),), (len(docs), 1)} or np.isnan(logits).any():
        raise LocalRerankerError("local_reranker_invalid_logits")
    return [_sigmoid(float(logit)) for logit in logits.flat]


def _score_batches(model: _LoadedModel, query: str, docs: Sequence[str], options: Any, deadline: float) -> list[float]:
    if len(docs) == 1:
        return _score_batch(model, query, docs, options, deadline)
    # Group similar lengths to limit padding, then restore the candidate indices used by the gatekeeper.
    indexed = sorted(enumerate(docs), key=lambda item: len(item[1]))
    scores = [0.0] * len(docs)
    for start in range(0, len(indexed), _BATCH_SIZE):
        _remaining(deadline)
        batch = indexed[start : start + _BATCH_SIZE]
        batch_scores = _score_batch(model, query, [doc for _, doc in batch], options, deadline)
        for (index, _), score in zip(batch, batch_scores, strict=True):
            scores[index] = score
    return scores


def validate_rerank_max_length(value: object) -> int:
    """Return a supported tokenizer limit, rejecting booleans and out-of-range values."""
    if type(value) is not int or not 1 <= value <= 8192:
        raise ValueError("max_length must be between 1 and 8192")
    return value


@dataclass
class _ScoreJob:
    future: Future[list[float]]
    run_options: Any = None
    cancelled: bool = False
    cancel_lock: threading.Lock = field(default_factory=threading.Lock)


class LocalOnnxReranker:
    """Own one lazy CPU session and serialize encoding and inference against a caller deadline."""

    IDLE_SECONDS = 1800.0
    _instances: dict[tuple[Path, int, tuple[tuple[str, str], ...]], LocalOnnxReranker] = {}
    _instances_lock = threading.Lock()

    def __init__(self, model_dir: Path, max_threads: int, *, expected_sha256: Mapping[str, str] | None = None) -> None:
        self._model_dir = model_dir
        self._max_threads = max_threads
        self._pins = _model_pins(expected_sha256)
        self._slot = threading.Lock()
        self._loaded: _LoadedModel | None = None
        self._idle_timer: threading.Timer | None = None
        self._last_used = 0.0

    @classmethod
    def instance(
        cls,
        model_dir: Path | None = None,
        max_threads: int = _DEFAULT_MAX_THREADS,
        *,
        expected_sha256: Mapping[str, str] | None = None,
    ) -> LocalOnnxReranker:
        """Reuse a process-local owner with the same cache path, threads and trusted pins."""
        if type(max_threads) is not int or max_threads < 1:
            raise ValueError("max_threads must be a positive integer")
        path = resolve_shared_model_dir() if model_dir is None else _safe_path(model_dir)
        pins = _model_pins(expected_sha256)
        key = path, max_threads, tuple(pins.items())
        with cls._instances_lock:
            if key not in cls._instances:
                cls._instances[key] = cls(path, max_threads, expected_sha256=pins)
            return cls._instances[key]

    def _arm_idle_timer(self, seconds: float) -> None:
        timer = threading.Timer(seconds, self._unload_idle)
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _unload_idle(self) -> None:
        with self._slot:
            left = self.IDLE_SECONDS - (time.monotonic() - self._last_used)
            if left > 0:
                self._arm_idle_timer(left)
            else:
                self._loaded = None
                self._idle_timer = None

    def _load_if_needed(self, deadline: float) -> _LoadedModel:
        """Reuse or load the session while the caller holds the scoring slot."""
        if self._loaded is None:
            self._loaded = _load_model(self._model_dir, self._max_threads, deadline, expected_sha256=self._pins)
        return self._loaded

    def _release_slot(self) -> None:
        """Keep a loaded session alive for the idle window before releasing the slot."""
        try:
            self._last_used = time.monotonic()
            if self._loaded is not None and self._idle_timer is None:
                self._arm_idle_timer(self.IDLE_SECONDS)
        finally:
            self._slot.release()

    def _warm(self, deadline: float) -> None:
        if not self._slot.acquire(timeout=_remaining(deadline)):
            raise TimeoutError("local_reranker_timeout")
        try:
            self._load_if_needed(deadline)
            _remaining(deadline)
        finally:
            self._release_slot()

    def _score_job(self, job: _ScoreJob, query: str, docs: Sequence[str], max_length: int, deadline: float) -> None:
        try:
            _remaining(deadline)
            # Native session construction has its own budget so a scoring timeout can leave a usable session.
            model = self._load_if_needed(_deadline(_COLD_LOAD_SECONDS))
            if job.cancelled:
                raise TimeoutError("local_reranker_timeout")
            _remaining(deadline)
            if max_length < model.tokenizer.num_special_tokens_to_add(is_pair=True):
                raise LocalRerankerError("local_reranker_max_length_too_short")
            model.tokenizer.enable_truncation(max_length=max_length)
            run_options = model.run_options()
            with job.cancel_lock:
                if job.cancelled:
                    run_options.terminate = True
                    raise TimeoutError("local_reranker_timeout")
                job.run_options = run_options
            scores = _score_batches(model, query, docs, run_options, deadline)
            _remaining(deadline)
        except (LocalRerankerError, TimeoutError) as exc:
            job.future.set_exception(exc)
        except Exception:  # noqa: BLE001 - native backend exceptions do not share a common public base type
            job.future.set_exception(LocalRerankerError("local_reranker_inference_failed"))
        else:
            job.future.set_result(scores)
        finally:
            self._release_slot()

    def score_pairs(
        self,
        query: str,
        documents: Sequence[str],
        *,
        remaining_seconds: float,
        max_length: int = 512,
    ) -> list[float]:
        """Score documents in order, raising on timeout or unavailable local assets."""
        deadline = _deadline(remaining_seconds)
        if not documents:
            return []
        validate_rerank_max_length(max_length)
        if not self._slot.acquire(timeout=_remaining(deadline)):
            raise TimeoutError("local_reranker_timeout")
        job = _ScoreJob(Future())
        try:
            threading.Thread(
                target=self._score_job,
                args=(job, query, documents, max_length, deadline),
                name="scope-recall-reranker-score",
                daemon=True,
            ).start()
        except RuntimeError:
            self._slot.release()
            raise
        try:
            scores = job.future.result(timeout=_remaining(deadline))
            _remaining(deadline)
            return scores
        except TimeoutError:
            with job.cancel_lock:
                job.cancelled = True
                if job.run_options is not None:
                    job.run_options.terminate = True
            raise TimeoutError("local_reranker_timeout") from None


def warm_local_reranker(model_dir: Path | None = None, *, timeout_seconds: float = 10.0) -> bool:
    """Prepare the process-local session for scoring, returning false on timeout or load failure."""
    try:
        deadline = _deadline(timeout_seconds)
        LocalOnnxReranker.instance(model_dir)._warm(deadline)
    except Exception:  # noqa: BLE001 - prewarming is best effort, including native backend failures
        return False
    return True


@dataclass(frozen=True, repr=False)
class _Endpoint:
    port: int
    token: str
    pid: int = 0


def library_endpoints_dir(data_directory: Path) -> Path:
    """Return the user's resident endpoint directory for ``data_directory`` without upward adapter imports."""
    resolved = Path(data_directory).expanduser().resolve()
    anchor = resolved
    if resolved.name == "data" and (resolved.parent / "codex-installation.json").is_file():
        anchor = resolved.parent
    elif resolved.name == "scope-recall" and (resolved / "installation.json").is_file():
        try:
            manifest = _read_json(resolved / "installation.json", limit=4 * 1024 * 1024)
        except (OSError, ValueError, RecursionError, LocalRerankerError):
            manifest = {}
        if (
            manifest.get("schema_version") == "scope-recall.hermes-installation.v3"
            and manifest.get("installation_kind", "local") == "local"
        ):
            anchor = resolved.parent
    digest = hashlib.sha256(os.path.normcase(str(anchor)).encode("utf-8")).hexdigest()[:16]
    return Path.home() / ".cache" / "scope-recall" / "hook-endpoints" / digest


def _read_endpoint(path: Path, *, require_resident: bool = False) -> _Endpoint | None:
    try:
        info = _read_json(path)
        if info.get("address", _LOOPBACK) != _LOOPBACK or info.get("rerank") is False:
            return None
        if require_resident and (info.get("resident") is not True or info.get("rerank") is not True):
            return None
        port, token, pid, start = (info[key] for key in ("port", "token", "pid", "start"))
        if type(port) is not int or not 1 <= port <= 65535 or not isinstance(token, str):
            return None
        if not 1 <= len(token) <= 512 or not all(32 < ord(c) < 127 for c in token):
            return None
        state = probe_process(pid)
    except (OSError, ValueError, KeyError, RecursionError, LocalRerankerError):
        return None
    # The publication identifies a live process. Platforms without a start token
    # (such as macOS) degrade to pid + null token; the challenge below proves the connection.
    token_ok = (
        isinstance(start, str) and bool(start) and start == state.start_token
        if state.start_token is not None
        else start is None
    )
    if not state.running or not token_ok:
        return None
    return _Endpoint(port, token, int(pid))


def _find_endpoint_record(
    path: Path, *, directory: bool, deadline: float | None = None, exclude_pid: int | None = None
) -> tuple[Path, _Endpoint] | None:
    paths = path.glob("*.json") if directory else (path,)
    for record in paths:
        if deadline is not None:
            _remaining(deadline)
        endpoint = _read_endpoint(record, require_resident=directory)
        if endpoint is not None and endpoint.pid != exclude_pid:
            return record, endpoint
    return None


def _find_endpoint(
    path: Path, *, directory: bool, deadline: float | None = None, exclude_pid: int | None = None
) -> _Endpoint | None:
    found = _find_endpoint_record(path, directory=directory, deadline=deadline, exclude_pid=exclude_pid)
    return found[1] if found is not None else None


def _validate_scores(result: object, count: int) -> list[float]:
    scores = result.get("scores") if isinstance(result, dict) and result.get("model") == MODEL_ID else None
    if not isinstance(scores, list) or len(scores) != count:
        raise LocalRerankerError("local_reranker_invalid_response")
    if not all(type(score) in (int, float) and 0 <= score <= 1 for score in scores):
        raise LocalRerankerError("local_reranker_invalid_response")
    return [float(score) for score in scores]


def _interrupt_socket(stream: socket.socket) -> None:
    """End a pending HTTP read at its wall deadline, including a trickle of partial headers."""
    try:
        stream.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def model_status_paths(target_dir: Path) -> tuple[Path, ...]:
    """Return the paths whose state can change model readiness."""
    return (target_dir, *(target_dir / name for name in (_MANIFEST, _TOKENIZER, _DOWNLOAD_LOCK, *_MODEL_FILES)))


def loopback_proof(token: str, *parts: str) -> str:
    """Sign NUL-delimited UTF-8 fields, starting with the route's purpose."""
    return hmac.new(token.encode("utf-8"), "\x00".join(parts).encode("utf-8"), hashlib.sha256).hexdigest()


def matches_loopback_proof(given: str | None, token: str, *parts: str) -> bool:
    """Compare the supplied wire proof without timing differences for matching prefixes."""
    return hmac.compare_digest((given or "").encode("ascii", "replace"), loopback_proof(token, *parts).encode("ascii"))


def loopback_hello(connection: http.client.HTTPConnection, token: str, wait: float = PROOF_SECONDS) -> str:
    """Return ok, busy or unproven for the already connected socket."""
    stream = connection.sock
    if stream is None or wait <= 0:
        return "unproven"
    timeout = min(PROOF_SECONDS, wait)
    deadline = time.monotonic() + timeout
    timer = threading.Timer(timeout, _interrupt_socket, args=(stream,))
    timer.daemon = True
    timer.start()
    nonce = secrets.token_hex(16)
    try:
        stream.settimeout(timeout)
        connection.request("POST", "/hello", body=b"", headers={NONCE_HEADER: nonce})
        with connection.getresponse() as hello:
            if hello.status == 503:
                return "busy"
            if (
                hello.status == 200
                and not hello.will_close
                and matches_loopback_proof(hello.getheader(PROOF_HEADER), token, "hello", nonce)
            ):
                if (
                    len(hello.read(_MAX_HELLO_BYTES + 1)) <= _MAX_HELLO_BYTES
                    and connection.sock is stream
                    and time.monotonic() < deadline
                ):
                    return "ok"
    except (TimeoutError, OSError, http.client.HTTPException):
        pass
    finally:
        timer.cancel()
    return "unproven"


class LoopbackRerankClient:
    """Send scores through the authenticated resident without loading inference dependencies."""

    def __init__(self, endpoint_path: Path) -> None:
        """Use a resident JSON record or the directory returned by ``local_endpoint.endpoints(home)``."""
        self._path = Path(endpoint_path)

    def _endpoint(self, deadline: float) -> _Endpoint:
        endpoint = _find_endpoint(self._path, directory=self._path.is_dir(), deadline=deadline)
        if endpoint is None:
            raise LocalRerankerError("local_reranker_endpoint_unavailable")
        return endpoint

    def score_pairs(self, query: str, documents: Sequence[str], *, remaining_seconds: float) -> list[float]:
        """Return the resident's scores for this request, within the caller's remaining budget."""
        deadline = _deadline(remaining_seconds)
        if not documents:
            return []
        endpoint = self._endpoint(deadline)
        return self._score_at_endpoint(endpoint, query, documents, deadline)

    @staticmethod
    def _send_rerank(
        connection: http.client.HTTPConnection,
        endpoint: _Endpoint,
        query: str,
        documents: Sequence[str],
        deadline: float,
    ) -> tuple[list[float], bool]:
        stream = connection.sock
        if stream is None:
            raise LocalRerankerError("local_reranker_endpoint_unproven")
        remaining = min(RERANK_MAX_SECONDS, _remaining(deadline))
        body = json.dumps(
            {"query": query, "documents": list(documents), "remaining": remaining}, ensure_ascii=False
        ).encode("utf-8")
        nonce = secrets.token_hex(16)
        stream.settimeout(_remaining(deadline))
        connection.request(
            "POST",
            "/rerank",
            body=body,
            headers={
                "Content-Type": "application/json",
                NONCE_HEADER: nonce,
                PROOF_HEADER: loopback_proof(endpoint.token, "rerank", nonce, hashlib.sha256(body).hexdigest()),
            },
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise LocalRerankerError("local_reranker_endpoint_refused")
            limit = len(documents) * 32 + 512
            data = response.read(limit + 1)
            signature = response.getheader(PROOF_HEADER)
            keep_alive = not response.will_close and response.getheader(KEEP_ALIVE_HEADER) == "1"
        _remaining(deadline)
        if signature is not None and not matches_loopback_proof(
            signature, endpoint.token, "rerank", nonce, hashlib.sha256(data).hexdigest()
        ):
            raise LocalRerankerError("local_reranker_invalid_response")
        scores = json.loads(data) if len(data) <= limit else None
        return _validate_scores(scores, len(documents)), keep_alive

    @staticmethod
    def _score_at_endpoint(
        endpoint: _Endpoint,
        query: str,
        documents: Sequence[str],
        deadline: float,
        *,
        reuse_connection: http.client.HTTPConnection | None = None,
        return_connection: list[http.client.HTTPConnection] | None = None,
    ) -> list[float]:
        connection = (
            reuse_connection
            if reuse_connection is not None
            else http.client.HTTPConnection(_LOOPBACK, endpoint.port, timeout=_remaining(deadline))
        )
        timer = None
        proven = reuse_connection is not None
        keep_open = False
        try:
            if reuse_connection is None:
                connection.connect()
            stream = connection.sock
            if stream is None:
                raise LocalRerankerError("local_reranker_endpoint_unproven")
            timer = threading.Timer(_remaining(deadline), _interrupt_socket, args=(stream,))
            timer.daemon = True
            timer.start()
            if not proven:
                hello = loopback_hello(connection, endpoint.token, _remaining(deadline))
                if hello != "ok":
                    code = "endpoint_refused" if hello == "busy" else "endpoint_unproven"
                    raise LocalRerankerError(f"local_reranker_{code}")
                proven = True
            scores, keep_alive = LoopbackRerankClient._send_rerank(connection, endpoint, query, documents, deadline)
            if keep_alive and return_connection is not None and connection.sock is not None:
                return_connection.append(connection)
                keep_open = True
            return scores
        except TimeoutError:
            if not proven:
                raise LocalRerankerError("local_reranker_endpoint_unproven") from None
            raise TimeoutError("local_reranker_timeout") from None
        except (OSError, http.client.HTTPException, ValueError, RecursionError):
            if not proven:
                raise LocalRerankerError("local_reranker_endpoint_unproven") from None
            _remaining(deadline)
            raise LocalRerankerError("local_reranker_invalid_response") from None
        finally:
            if timer is not None:
                timer.cancel()
            if not keep_open:
                connection.close()


def handle_rerank_payload(payload: dict, *, model_dir: Path | None = None) -> dict:
    """Validate authenticated request fields and score through the resident's process-local session."""
    if not isinstance(payload, dict):
        raise ValueError("invalid reranker payload")
    query, docs, remaining = (payload.get(name) for name in ("query", "documents", "remaining"))
    if not isinstance(query, str) or not isinstance(docs, list) or not all(isinstance(doc, str) for doc in docs):
        raise ValueError("invalid reranker query or documents")
    if (
        not isinstance(remaining, (int, float))
        or isinstance(remaining, bool)
        or not 0 < remaining < threading.TIMEOUT_MAX
    ):
        raise ValueError("invalid reranker remaining budget")
    max_length = validate_rerank_max_length(payload.get("max_length", _GATEKEEPER_MAX_LENGTH))
    scores = LocalOnnxReranker.instance(model_dir).score_pairs(
        query, docs, remaining_seconds=remaining, max_length=max_length
    )
    return {"scores": scores, "model": MODEL_ID}


_PROCESS_OWNS_RESIDENT_RERANK = False


def set_in_process_owner(enabled: bool = True) -> None:
    """Mark this resident process as the designated machine-wide ONNX owner."""
    global _PROCESS_OWNS_RESIDENT_RERANK
    _PROCESS_OWNS_RESIDENT_RERANK = bool(enabled)


def is_in_process_owner(endpoints_dir: Path | None = None) -> bool:
    """Whether this OS process is itself the published resident for ``endpoints_dir``."""
    if _PROCESS_OWNS_RESIDENT_RERANK:
        return True
    if endpoints_dir is None or not endpoints_dir.is_dir():
        return False
    pid = os.getpid()
    return any(
        (ep := _read_endpoint(record, require_resident=True)) is not None and ep.pid == pid
        for record in endpoints_dir.glob("*.json")
    )


def _has_model_files(target_dir: Path) -> bool:
    """Cheap stat-only check for consumer availability; the resident owns SHA-256 verification."""
    try:
        tokenizer = _safe_path(target_dir / _TOKENIZER)
        tok_stat = tokenizer.stat()
        if not stat.S_ISREG(tok_stat.st_mode) or tok_stat.st_size == 0:
            return False
        for name in _MODEL_FILES:
            try:
                model_stat = _safe_path(target_dir / name).stat()
            except (OSError, LocalRerankerError):
                continue
            if stat.S_ISREG(model_stat.st_mode) and model_stat.st_size > 0:
                return True
    except (OSError, LocalRerankerError):
        return False
    return False


class _RuntimeLocalScorer:
    """Callable scorer that discovers the resident dynamically and reuses proven keep-alive sockets."""

    def __init__(
        self,
        *,
        endpoints_dir: Path,
        shared_model_dir: Path,
        allow_in_process: bool,
    ) -> None:
        self._endpoints_dir = endpoints_dir
        self._shared_model_dir = shared_model_dir
        self._allow_in_process = allow_in_process
        self._state_lock = threading.Lock()
        self._cached_endpoint: tuple[Path, int, int, float, _Endpoint] | None = None
        self._conn: http.client.HTTPConnection | None = None
        self._conn_key: tuple[int, str] | None = None
        self._conn_used = 0.0
        self._conn_timer: threading.Timer | None = None

    @property
    def _owns_in_process(self) -> bool:
        return self._allow_in_process or is_in_process_owner(self._endpoints_dir)

    def _invalidate_endpoint(self) -> None:
        conn = None
        with self._state_lock:
            self._cached_endpoint = None
            conn, self._conn, self._conn_key = self._conn, None, None
            if self._conn_timer is not None:
                self._conn_timer.cancel()
                self._conn_timer = None
        if conn is not None:
            conn.close()

    def close(self) -> None:
        """Close any cached loopback keep-alive socket held for this scorer."""
        self._invalidate_endpoint()

    def _take_connection(self, endpoint: _Endpoint) -> http.client.HTTPConnection | None:
        key = (endpoint.port, endpoint.token)
        stale: http.client.HTTPConnection | None = None
        chosen: http.client.HTTPConnection | None = None
        with self._state_lock:
            if self._conn is not None:
                if self._conn_key == key and time.monotonic() - self._conn_used < _KEEP_ALIVE_IDLE_SECONDS:
                    chosen = self._conn
                else:
                    stale = self._conn
                self._conn = None
                self._conn_key = None
        if stale is not None:
            stale.close()
        return chosen

    def _store_connection(self, endpoint: _Endpoint, connection: http.client.HTTPConnection) -> None:
        key = (endpoint.port, endpoint.token)
        replaced: http.client.HTTPConnection | None = None
        with self._state_lock:
            replaced = self._conn
            self._conn = connection
            self._conn_key = key
            self._conn_used = time.monotonic()
            if self._conn_timer is not None:
                self._conn_timer.cancel()
            timer = threading.Timer(_KEEP_ALIVE_IDLE_SECONDS, self._close_idle_connection)
            timer.daemon = True
            timer.start()
            self._conn_timer = timer
        if replaced is not None and replaced is not connection:
            replaced.close()

    def _close_idle_connection(self) -> None:
        stale: http.client.HTTPConnection | None = None
        with self._state_lock:
            if self._conn is not None and time.monotonic() - self._conn_used >= _KEEP_ALIVE_IDLE_SECONDS:
                stale, self._conn, self._conn_key = self._conn, None, None
                self._conn_timer = None
        if stale is not None:
            stale.close()

    def _live_resident(self, deadline: float | None = None) -> _Endpoint | None:
        # Stat-verify positive discoveries so unlinks apply immediately without repeating glob+probe_process.
        now = time.monotonic()
        with self._state_lock:
            cached = self._cached_endpoint
        if cached is not None:
            record_path, mtime_ns, size, verified_at, endpoint = cached
            if now - verified_at < _ENDPOINT_CACHE_TTL_SECONDS:
                try:
                    info = record_path.stat()
                    if info.st_mtime_ns == mtime_ns and info.st_size == size:
                        return endpoint
                except OSError:
                    pass
            with self._state_lock:
                if self._cached_endpoint is cached:
                    self._cached_endpoint = None
        # A resident handles its own queries in-process instead of recursing through its HTTP server.
        found = _find_endpoint_record(self._endpoints_dir, directory=True, deadline=deadline, exclude_pid=os.getpid())
        if found is None:
            return None
        record_path, endpoint = found
        try:
            info = record_path.stat()
        except OSError:
            return endpoint
        with self._state_lock:
            self._cached_endpoint = (record_path, info.st_mtime_ns, info.st_size, time.monotonic(), endpoint)
        return endpoint

    def has_local_assets(self) -> bool:
        """Whether local ONNX model files are provisioned on disk for this store."""
        return _has_model_files(self._shared_model_dir)

    def is_available(self) -> bool:
        """Whether local model files or a live resident endpoint are currently available."""
        if self._live_resident() is not None:
            return True
        if not _has_model_files(self._shared_model_dir):
            return False
        if self._owns_in_process:
            return all(find_spec(dep) is not None for dep in _OPTIONAL_DEPS)
        return True

    def _score_via_resident(
        self, endpoint: _Endpoint, query: str, documents: Sequence[str], deadline: float
    ) -> list[float]:
        pooled = self._take_connection(endpoint)
        returned: list[http.client.HTTPConnection] = []
        if pooled is not None:
            try:
                scores = LoopbackRerankClient._score_at_endpoint(
                    endpoint,
                    query,
                    documents,
                    deadline,
                    reuse_connection=pooled,
                    return_connection=returned,
                )
                if returned:
                    self._store_connection(endpoint, returned[0])
                return scores
            except LocalRerankerError as exc:
                if exc.code != "local_reranker_invalid_response":
                    self._invalidate_endpoint()
                    raise
                returned.clear()
        try:
            scores = LoopbackRerankClient._score_at_endpoint(
                endpoint, query, documents, deadline, return_connection=returned
            )
        except Exception:
            self._invalidate_endpoint()
            raise
        if returned:
            self._store_connection(endpoint, returned[0])
        return scores

    def __call__(self, query: str, documents: Sequence[str], remaining_seconds: float) -> list[float]:
        deadline = _deadline(remaining_seconds)
        if not documents:
            return []
        if endpoint := self._live_resident(deadline):
            return self._score_via_resident(endpoint, query, documents, deadline)
        if not self._owns_in_process:
            raise LocalRerankerError("local_reranker_endpoint_unavailable")
        return LocalOnnxReranker.instance(self._shared_model_dir).score_pairs(
            query, documents, remaining_seconds=_remaining(deadline), max_length=_GATEKEEPER_MAX_LENGTH
        )


def make_runtime_local_scorer(data_directory: Path, *, allow_in_process: bool = True):
    """Discover the resident on each request and allow the ONNX owner to fall back to its local session."""
    endpoints_dir = library_endpoints_dir(data_directory)
    shared_model_dir = resolve_shared_model_dir(data_directory)
    scorer = _RuntimeLocalScorer(
        endpoints_dir=endpoints_dir,
        shared_model_dir=shared_model_dir,
        allow_in_process=allow_in_process,
    )
    # Retain the scorer dynamically even before the resident or model files are ready so warmup takes effect
    # without restarting long-lived processes.
    return scorer
