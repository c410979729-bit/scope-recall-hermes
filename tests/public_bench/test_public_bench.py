"""Offline contracts for public-data adapters, cache fencing and statistics."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sqlite3
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent

# Standalone runners and pytest share these helpers without installing them in
# the product wheel; conftest establishes their test-directory import path.
from cache import RequestCache, digest  # noqa: E402
from cases import LOCOMO_CATEGORIES, Case, Turn, fixed_splits, longmemeval  # noqa: E402
from lab import Lab  # noqa: E402
from paired_statistics import holm, paired_binary  # noqa: E402
from ports import (  # noqa: E402
    CachedEmbedder,
    CachedModel,
    EvaluatorEmbedding,
    FakeEmbedder,
    Ports,
    normalized_messages,
    route_pricing,
)
from run import alternative_context  # noqa: E402
from translate import validate  # noqa: E402


def _question():
    turn = Turn(
        "TEST-turn", "TEST-session", "user", "TEST orchard color amber remains stable.", "2020-01-01T00:00:00Z", True
    )
    return Case(
        "TEST-question", "single-session-user", "What color?", "2020-02-01T00:00:00Z", "amber", (turn.session,), (turn,)
    )


@dataclass(frozen=True)
class EmbeddingSource:
    """Minimal stored-source shape for testing cache identity and source ordering."""

    ref: str
    revision: int
    event: dict


@pytest.mark.parametrize(
    "batch,single", [("embed_sources", "embed_source"), ("embed_texts", "embed_text"), ("embed_queries", "embed_query")]
)
def test_embedding_batches_reuse_single_keys_and_only_send_ordered_misses(tmp_path, monkeypatch, batch, single):
    cache = RequestCache(tmp_path / "cache.sqlite3")
    fake, calls = FakeEmbedder(), []
    items = [f"TEST orchard {index}" for index in range(3)]
    if single == "embed_source":
        items = [EmbeddingSource(f"event-{index}", 1, {"content": item}) for index, item in enumerate(items)]
        record = asdict(items[1])
        refs = {items[1].ref: f"source:{digest({key: value for key, value in record.items() if key != 'ref'})}"}
        request = {"source": record, "encoding": "document"}
    else:
        refs = {}
        request = {"text": items[1], "encoding": "query" if single == "embed_query" else "document"}
    operation = "query_embedding" if single == "embed_query" else "document_embedding"
    expected = tuple(getattr(fake, single)(item) for item in items)
    cache.call(operation, request, {"model": "TEST"}, refs, lambda: expected[1])
    original = getattr(fake, batch)

    def record_batch(selected, **kwargs):
        calls.append((selected, kwargs))
        return original(selected, **kwargs)

    monkeypatch.setattr(fake, batch, record_batch)
    cached = CachedEmbedder(fake, cache, {"model": "TEST"})
    assert getattr(cached, batch)(items, remaining_seconds=17) == expected
    assert calls == [([items[0], items[2]], {"remaining_seconds": 17})]
    assert tuple(getattr(cached, single)(item) for item in items) == expected
    assert getattr(cached, batch)(list(reversed(items))) == tuple(reversed(expected))
    replay = CachedEmbedder(fake, RequestCache(cache.path, only=True), cached.config)
    assert getattr(replay, batch)(items) == expected
    if single == "embed_source":
        assert getattr(replay, batch)([replace(item, ref=f"remapped-{i}") for i, item in enumerate(items)]) == expected
    assert getattr(replay, batch)([]) == ()
    assert len(calls) == 1
    missing = EmbeddingSource("missing", 1, {"content": "TEST absent"}) if single == "embed_source" else "TEST absent"
    with pytest.raises(RuntimeError, match="cache_miss"):
        getattr(replay, batch)([items[0], missing])
    assert len(calls) == 1


@dataclass(frozen=True)
class ScannedSource:
    ref: str
    revision: int
    event: dict
    content_secret_scan: tuple | None = None


def test_a_stored_secret_scan_verdict_keeps_the_cached_embedding_identity(tmp_path):
    """A release that stores the body's scan verdict still replays embeddings cached before it had one."""
    fake = FakeEmbedder()
    first = CachedEmbedder(fake, RequestCache(tmp_path / "cache.sqlite3"), {"model": "TEST"})
    expected = first.embed_source(EmbeddingSource("event-1", 1, {"content": "TEST orchard"}))
    scanned = ScannedSource("event-9", 1, {"content": "TEST orchard"}, ("TEST-rules", "TEST-sha", ()))
    replay = CachedEmbedder(fake, RequestCache(tmp_path / "cache.sqlite3", only=True), {"model": "TEST"})
    assert replay.embed_source(scanned) == expected


def test_adoption_judgements_without_sources_or_candidates_are_cached(tmp_path):
    """Adoption's locate stage sends fragments, not sources and candidates, through the same judge port."""
    calls = []

    def judge(messages, **kwargs):
        calls.append(messages)
        return json.dumps({"fragment_id": 2})

    cached = CachedModel(SimpleNamespace(judge=judge), RequestCache(tmp_path / "cache.sqlite3"), {"model": "TEST"})
    fragments = [{"id": 1, "text": "TEST A"}, {"id": 2, "text": "TEST B"}]
    body = {"confirmation": "TEST 好，就用方案二", "fragments": fragments}
    messages = [{"role": "system", "content": "TEST locate"}, {"role": "user", "content": json.dumps(body)}]
    assert json.loads(cached.judge(messages)) == {"fragment_id": 2}
    assert json.loads(cached.judge(messages)) == {"fragment_id": 2}
    assert len(calls) == 1


@pytest.mark.parametrize("available", [(), ("embed_texts",), ("embed_sources", "embed_queries")])
def test_cached_embedding_advertises_exact_wrapped_batch_capabilities(tmp_path, available):
    wrapped = SimpleNamespace(**{name: lambda items, **kwargs: () for name in available})
    cached = CachedEmbedder(wrapped, RequestCache(tmp_path / "cache.sqlite3"), {})
    for name in ("embed_sources", "embed_texts", "embed_queries"):
        assert hasattr(cached, name) == (name in available)
    with pytest.raises(AttributeError):
        _ = cached.unsupported


@pytest.mark.parametrize("count", [0, 1, 3])
def test_embedding_batch_shape_mismatch_writes_no_partial_cache(tmp_path, count):
    wrapped = SimpleNamespace(embed_texts=lambda items, **kwargs: [(1.0,)] * count)
    cache = RequestCache(tmp_path / "cache.sqlite3")
    with pytest.raises(ValueError, match="embedding_batch_shape"):
        CachedEmbedder(wrapped, cache, {}).embed_texts(["TEST first", "TEST second"])
    with sqlite3.connect(cache.path) as connection:
        assert connection.execute("SELECT count(*) FROM responses").fetchone()[0] == 0


def test_product_source_group_uses_one_cached_embedding_request(tmp_path, monkeypatch):
    ports = Ports(RequestCache(tmp_path / "cache.sqlite3"))
    calls, original = [], ports.embedder.embedder.embed_sources

    def batch(sources, **kwargs):
        calls.append(len(sources))
        return original(sources, **kwargs)

    monkeypatch.setattr(ports.embedder.embedder, "embed_sources", batch)
    store = Lab(tmp_path / "store", ports, now=_question().at)
    try:
        for index in range(3):
            store.capture(replace(_question().turns[0], key=f"TEST-{index}"))
        receipt = store.core.drain_worker(
            store.context, owner_id="TEST-worker", embed=store.embed, max_items=256, remaining_seconds=120
        )
        assert calls == [3]
        assert sum(row[3] for row in store.state()["work"] if row[:2] == ("embed", "done")) == 3
        assert receipt.processed >= 3
    finally:
        store.close()


def _evaluator_route():
    """A synthetic Gemini route that is intercepted before any network access."""
    return {
        "credential_env": "TEST_EMBEDDING_KEY",
        "model": "TEST-embedding",
        "endpoint": "https://example.invalid/v1beta/models/TEST-embedding:batchEmbedContents",
        "dimensions": 8,
        "dialect": "gemini",
    }


def test_evaluator_embedding_chunks_encodes_authenticates_and_replays(tmp_path, monkeypatch):
    import ports as ports_module
    from scope_recall.core.recall_policy import encode_embedding_text
    from scope_recall.runtime.embedding_models import MAX_EMBED_BATCH, build_gemini_embed_body

    route, calls = _evaluator_route(), []
    monkeypatch.setenv(route["credential_env"], "TEST-synthetic-header-value")

    def send(request, *, timeout):
        body = json.loads(request.data)
        calls.append((request, body, timeout))
        vectors = [{"values": [float(index + 1), *([1.0] * 7)]} for index in range(len(body["requests"]))]
        return _JsonResponse({"embeddings": vectors})

    monkeypatch.setattr(ports_module.urllib.request, "urlopen", send)
    cache = RequestCache(tmp_path / "cache.sqlite3")
    embedder = CachedEmbedder(EvaluatorEmbedding(route), cache, route)
    texts = [f'TEST public history {index} api_key: "TEST-not-a-real-key-0123456789"' for index in range(205)]
    documents = embedder.embed_texts(texts, remaining_seconds=19)
    assert len(documents) == len(texts)
    assert [len(body["requests"]) for _, body, _ in calls] == [MAX_EMBED_BATCH, MAX_EMBED_BATCH, 5]
    assert documents[0] == documents[100] == documents[200] == (1.0,) * 8
    query = embedder.embed_query(texts[0])
    for request, _, _timeout in calls:
        assert request.full_url == route["endpoint"] and "TEST-synthetic-header-value" not in request.full_url
        assert request.get_header("X-goog-api-key") == "TEST-synthetic-header-value"
        assert request.get_header("Content-type") == "application/json" and request.method == "POST"
    assert calls[0][2] == 19
    assert calls[0][0].data == build_gemini_embed_body(
        [encode_embedding_text(text, kind="document") for text in texts[:100]], model=route["model"], dimensions=8
    )
    assert calls[-1][0].data == build_gemini_embed_body(
        [encode_embedding_text(texts[0], kind="query")], model=route["model"], dimensions=8
    )
    embedder.embed_texts([texts[1], "TEST additional first", "TEST additional second"])
    assert len(calls[-1][1]["requests"]) == 2
    before = len(calls)
    monkeypatch.delenv(route["credential_env"])
    replay = CachedEmbedder(EvaluatorEmbedding(route), RequestCache(cache.path, only=True), route)
    assert replay.embed_texts(list(reversed(texts))) == tuple(reversed(documents))
    assert replay.embed_query(texts[0]) == query
    assert len(calls) == before
    with sqlite3.connect(cache.path) as connection:
        stored = str(connection.execute("SELECT request,response FROM responses").fetchall())
    assert "TEST-synthetic-header-value" not in stored


class _JsonResponse:
    """Context-managed in-memory HTTP JSON response for offline request checks."""

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def test_evaluator_embedding_rejects_wrong_response_count(tmp_path, monkeypatch):
    import ports as ports_module
    from scope_recall.runtime.models import AuxiliaryModelError

    monkeypatch.setenv("TEST_EMBEDDING_KEY", "TEST-synthetic-header-value")
    monkeypatch.setattr(ports_module.urllib.request, "urlopen", lambda *a, **kw: _JsonResponse({"embeddings": []}))
    cache = RequestCache(tmp_path / "cache.sqlite3")
    with pytest.raises(AuxiliaryModelError, match="unsupported_response_shape"):
        CachedEmbedder(EvaluatorEmbedding(_evaluator_route()), cache, {}).embed_texts(["TEST text"])
    with sqlite3.connect(cache.path) as connection:
        assert connection.execute("SELECT count(*) FROM responses").fetchone()[0] == 0


def test_naive_rag_uses_evaluator_batch_embedding_without_product_calls():
    calls = []
    evaluator = SimpleNamespace(
        embed_query=lambda query, **kw: (1.0, 0.0),
        embed_texts=lambda texts, **kw: calls.append(texts) or [(1.0, 0.0)] * len(texts),
    )
    alternative_context(_question(), SimpleNamespace(evaluator_embedder=evaluator), "naive-rag")
    assert calls == [[turn.content for turn in _question().turns]]


@pytest.mark.parametrize(
    "option,value",
    [
        ("--workers", "0"),
        ("--workers", "65"),
        ("--settle-seconds", "0"),
        ("--settle-seconds", "-1"),
        ("--settle-seconds", "nan"),
        ("--settle-seconds", "inf"),
        ("--start-interval-seconds", "-1"),
        ("--start-interval-seconds", "nan"),
        ("--start-interval-seconds", "inf"),
    ],
)
def test_runner_rejects_invalid_concurrency_and_settle_limits(tmp_path, monkeypatch, option, value):
    import run

    monkeypatch.setattr(
        sys, "argv", ["run.py", "--data", str(tmp_path), "--output", str(tmp_path), "--fake", option, value]
    )
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "options,workers,seconds",
    [
        ([], 4, 900),
        (["--workers", "64", "--settle-seconds", "123.5"], 64, 123.5),
        (["--workers", "1", "--settle-seconds", "0.5"], 1, 0.5),
    ],
)
def test_runner_records_and_passes_concurrency_and_settle_limits(tmp_path, monkeypatch, options, workers, seconds):
    import run

    data, output, seen = tmp_path / "data", tmp_path / "output", []
    _data_manifest(data)
    _stub_lab(monkeypatch)
    monkeypatch.setattr(run.Lab, "settle", lambda self, **kwargs: seen.append(kwargs) or {"status": "complete"})
    monkeypatch.setattr(run, "longmemeval", lambda _: [replace(_question(), id=str(i)) for i in range(500)])
    monkeypatch.setattr(run, "official_prompts", lambda _: {"default": "{}{}{}"})
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--data", str(data), "--output", str(output), "--fake", "--limit", "1", *options]
    )
    run.main()
    report = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert report["workers"] == workers and report["settle_seconds"] == seconds
    assert seen == [{"wall_seconds": seconds}]
    assert report["pipeline_states"] == {"complete": 1}


def test_runner_starts_the_first_wave_apart_and_records_the_interval(tmp_path, monkeypatch):
    import run

    data, output, slept = tmp_path / "data", tmp_path / "output", []
    _data_manifest(data)
    _stub_lab(monkeypatch)
    monkeypatch.setattr(run, "longmemeval", lambda _: [replace(_question(), id=str(i)) for i in range(500)])
    monkeypatch.setattr(run, "official_prompts", lambda _: {"default": "{}{}{}"})
    monkeypatch.setattr(run.time, "sleep", slept.append)
    options = ["--limit", "5", "--workers", "3", "--start-interval-seconds", "2.5"]
    monkeypatch.setattr(sys, "argv", ["run.py", "--data", str(data), "--output", str(output), "--fake", *options])
    run.main()
    report = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert report["start_interval_seconds"] == 2.5 and report["completed_questions"] == 5
    assert sorted(slept) == [2.5, 5.0]


def _fake_reports(tmp_path, monkeypatch):
    """Run the fake split as asked and return each run's report, with the split file the runs wrote."""
    import run

    data = tmp_path / "data"
    _data_manifest(data)
    _stub_lab(monkeypatch)
    monkeypatch.setattr(run, "longmemeval", lambda _: [replace(_question(), id=str(i)) for i in range(500)])
    monkeypatch.setattr(run, "official_prompts", lambda _: {"default": "{}{}{}"})

    def report(name, *options):
        output = tmp_path / name
        argv = ["run.py", "--data", str(data), "--output", str(output), "--fake", "--limit", "7", *options]
        monkeypatch.setattr(sys, "argv", argv)
        run.main()
        return json.loads((output / "results.json").read_text(encoding="utf-8"))

    return report, data


@pytest.mark.parametrize("value", ["3/3", "1", "a/3", "0/0", "1/2/3"])
def test_runner_rejects_a_shard_outside_its_count(tmp_path, monkeypatch, value):
    import run

    argv = ["run.py", "--data", str(tmp_path), "--output", str(tmp_path), "--fake", "--shard", value]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        run.main()


def test_a_shard_runs_every_nth_question_of_the_selection(tmp_path, monkeypatch):
    report, _ = _fake_reports(tmp_path, monkeypatch)
    whole, shard = report("whole"), report("shard", "--shard", "1/3")
    assert [row["id"] for row in shard["results"]] == [row["id"] for row in whole["results"]][1::3]
    assert shard["shard"] == "1/3" and shard["questions"] == 2 and whole["shard"] is None


def test_merged_shards_give_the_report_of_one_run(tmp_path, monkeypatch):
    import merge_shards

    report, data = _fake_reports(tmp_path, monkeypatch)
    whole = report("whole")
    shards = [report(f"shard-{k}", "--shard", f"{k}/3") for k in (2, 0, 1)]
    order = json.loads((data / "longmemeval-splits.json").read_text(encoding="utf-8"))["dev"]
    merged = merge_shards.merge(shards, order)
    # Timings, worker counts and cache hits depend on how the questions were spread over processes.
    varying = {"results", "shard", "shards", "workers", "total_seconds", "cache"}
    assert {k: v for k, v in merged.items() if k not in varying} == {k: v for k, v in whole.items() if k not in varying}

    def rows(report):
        return [{k: v for k, v in row.items() if k not in {"total_seconds", "recall_ms"}} for row in report["results"]]

    assert rows(merged) == rows(whole)
    assert merged["shards"] == 3 and merged["workers"] == 3 * whole["workers"]
    with pytest.raises(ValueError, match="shards_incomplete"):
        merge_shards.merge(shards[:2], order)
    with pytest.raises(ValueError, match="shards_differ:settle_seconds"):
        merge_shards.merge([{**shards[0], "settle_seconds": 1.0}, *shards[1:]], order)


def test_evaluator_text_window_keeps_each_minute_under_its_limit():
    from ports import TextWindow

    now, slept = [0.0], []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    window = TextWindow(150, clock=lambda: now[0], sleep=sleep)
    window.admit(100)
    now[0] += 10
    window.admit(50)
    assert slept == []
    window.admit(100)
    assert slept == [50.0] and now[0] == 60.0


def _rate_limited(body: dict | None = None, headers: dict | None = None):
    import io
    import urllib.error

    payload = io.BytesIO(json.dumps(body or {}).encode())
    return urllib.error.HTTPError("https://example.invalid", 429, "Too Many Requests", headers or {}, payload)


@pytest.mark.parametrize(
    "refusals,slept,succeeds",
    [
        (
            [{"error": {"details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7s"}]}}],
            [7.0],
            True,
        ),
        ([{"error": {"details": [{"@type": "x.RetryInfo", "retryDelay": "900s"}]}}] * 4, [120.0] * 3, False),
        ([{}], [60.0], True),
        ([{}, {}], [60.0], False),
    ],
)
def test_evaluator_embedding_asks_again_only_as_a_rate_limit_reply_allows(monkeypatch, refusals, slept, succeeds):
    import urllib.error

    import ports as ports_module
    from ports import TextWindow

    monkeypatch.setenv("TEST_EMBEDDING_KEY", "TEST-synthetic-header-value")
    replies = [_rate_limited(body) for body in refusals] + [{"embeddings": [{"values": [1.0] * 8}]}]

    def send(request, *, timeout):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _JsonResponse(reply)

    monkeypatch.setattr(ports_module.urllib.request, "urlopen", send)
    waits = []
    embedder = EvaluatorEmbedding(_evaluator_route(), window=TextWindow(10_000, sleep=waits.append), sleep=waits.append)
    if succeeds:
        assert embedder.embed_texts(["TEST text"]) == ((1.0,) * 8,)
    else:
        with pytest.raises(urllib.error.HTTPError):
            embedder.embed_texts(["TEST text"])
    assert waits == slept


@pytest.mark.parametrize("stalls,succeeds", [(1, True), (2, False)])
def test_evaluator_embedding_asks_once_more_after_a_stalled_request(monkeypatch, stalls, succeeds):
    import ports as ports_module
    from ports import EMBED_TRANSPORT_WAIT_SECONDS, TextWindow

    monkeypatch.setenv("TEST_EMBEDDING_KEY", "TEST-synthetic-header-value")
    replies = [TimeoutError("The read operation timed out")] * stalls + [{"embeddings": [{"values": [1.0] * 8}]}]

    def send(request, *, timeout):
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return _JsonResponse(reply)

    monkeypatch.setattr(ports_module.urllib.request, "urlopen", send)
    waits = []
    embedder = EvaluatorEmbedding(_evaluator_route(), window=TextWindow(10_000, sleep=waits.append), sleep=waits.append)
    if succeeds:
        assert embedder.embed_texts(["TEST text"]) == ((1.0,) * 8,)
    else:
        with pytest.raises(TimeoutError):
            embedder.embed_texts(["TEST text"])
    assert waits == [EMBED_TRANSPORT_WAIT_SECONDS]


def test_evaluator_embedding_reads_a_retry_after_header():
    from ports import retry_hint

    assert retry_hint(_rate_limited(headers={"Retry-After": "12"})) == 12.0
    assert retry_hint(_rate_limited()) is None


def test_settle_waits_out_a_capacity_refusal_without_spending_business_advances(monkeypatch):
    import lab

    current, slept, rounds = [0.0], [], [0]
    monkeypatch.setattr(lab.time, "monotonic", lambda: current[0])

    def sleep(seconds):
        slept.append(seconds)
        current[0] += seconds

    def batch(*args, **kwargs):
        rounds[0] += 1
        return SimpleNamespace(processed=0)

    monkeypatch.setattr(lab.time, "sleep", sleep)
    refused = [("embed", "pending", "http_429|capacity:2", 3)]
    store = object.__new__(Lab)
    store.maintain_vectors = lambda **kwargs: None
    store.core, store.context = SimpleNamespace(drain_worker=batch), None
    store.ports = SimpleNamespace(model=None, cache=SimpleNamespace(raise_if_missing=lambda: None))
    store.embed = store.purge = None
    store.clock = SimpleNamespace(now="2023-05-20T00:00:00+00:00")
    store.state = lambda: {"work": refused if rounds[0] <= 20 else [], "candidates": [], "phases": {}, "next_at": None}
    result = store.settle(wall_seconds=3600)
    assert result["status"] == "complete"
    assert slept == [lab.THROTTLE_WAIT_SECONDS] * 20


@pytest.mark.parametrize(
    "rows,expected",
    [
        ([("embed", "pending", "http_429|capacity:1", 2)], True),
        ([("consolidate", "leased", "rate_limited", 1)], True),
        ([("embed", "pending", "auto_retry:1|http_503", 1)], True),
        ([("embed", "done", "http_429", 1)], False),
        ([("consolidate", "pending", "derivation_retry:1|derivation_invalid", 1)], False),
        ([("consolidate", "pending", None, 4)], False),
    ],
)
def test_throttled_reads_only_capacity_refusals_of_unfinished_work(rows, expected):
    from lab import throttled

    assert throttled({"work": rows}) is expected


def _stub_lab(monkeypatch, *, status="complete"):
    import run

    class StubLab:
        def __init__(self, *args, **kwargs):
            pass

        def capture(self, turn):
            return SimpleNamespace(durability="persisted")

        def settle(self, **kwargs):
            return {"status": status}

        def recall(self, case):
            return {"items": []}, 0

        def retrieved_sources(self, packet):
            return set(), set()

        def close(self):
            pass

    monkeypatch.setattr(run, "Lab", StubLab)


def _data_manifest(root):
    root.mkdir()
    records = {}
    for name, filename in (
        ("longmemeval", "longmemeval_s_cleaned.json"),
        ("longmemeval_judge", "lme-evaluate-qa.py.txt"),
    ):
        path = root / filename
        path.write_text("[]", encoding="utf-8")
        records[name] = {"file": filename, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "revision": "TEST"}
    (root / "datasets-manifest.json").write_text(json.dumps(records), encoding="utf-8")


def _sample(root):
    import sample_store

    root.mkdir()
    original = sample_store.create(root)
    (root / "sample.json").write_text(json.dumps(original), encoding="utf-8")
    return sample_store, Path(original["path"])


def test_split_has_fixed_disjoint_question_ids_and_is_order_independent():
    cases = [Case(str(index), "category", "question", "2020", "gold", (), ()) for index in range(500)]
    splits = fixed_splits(cases)
    assert splits == fixed_splits(list(reversed(cases)))
    sets = [set(splits[name]) for name in ("dev", "regression", "sealed")]
    assert list(map(len, sets)) == [50, 150, 300]
    assert len(set.union(*sets)) == 500
    assert all(not sets[a] & sets[b] for a, b in ((0, 1), (0, 2), (1, 2)))


def test_cache_remaps_refs_and_refuses_uncached_requests(tmp_path):
    cache = RequestCache(tmp_path / "requests.sqlite3")
    request = {
        "sources": [{"ref": "event-one", "revision": 2, "role": "user", "at": "2020", "chunk": 3}],
        "candidate": {"evidence_refs": ["event-one@2"]},
    }
    response = {"source_refs": ["event-one@2"], "quote": "unchanged prose"}
    assert cache.call("propose", request, {"weights": "a"}, {"event-one": "logical-1"}, lambda: response) == response
    second = deepcopy(request)
    second["sources"][0]["ref"] = "event-two"
    second["candidate"]["evidence_refs"] = ["event-two@2"]
    replay = RequestCache(cache.path, only=True)
    assert replay.call("propose", second, {"weights": "a"}, {"event-two": "logical-1"}, None)["source_refs"] == [
        "event-two@2"
    ]
    for field, value in (("role", "assistant"), ("at", "2021"), ("revision", 3), ("chunk", 4)):
        changed = deepcopy(second)
        changed["sources"][0][field] = value
        with pytest.raises(RuntimeError, match="cache_miss"):
            replay.call("propose", changed, {"weights": "a"}, {"event-two": "logical-1"}, None)
    with pytest.raises(RuntimeError, match="cache_miss"):
        replay.call("propose", second, {"weights": "b"}, {"event-two": "logical-1"}, None)


def test_query_embedding_cache_never_reuses_document_encoding(tmp_path):
    ports = Ports(RequestCache(tmp_path / "requests.sqlite3"))
    ports.embedder.embed_text("TEST synthetic text")
    ports.embedder.embed_query("TEST synthetic text")
    assert ports.cache.misses == 2
    assert len(ports.embedder.embed_query("TEST synthetic text")) == 3072
    assert ports.cache.hits == 1


def test_formatted_request_refs_are_normalized_and_source_prose_is_preserved():
    messages = [
        {"role": "system", "content": "TEST system prompt"},
        {"role": "user", "content": json.dumps({"source_ref": "event-one", "content": "event-one@2"})},
    ]
    normalized = normalized_messages(messages, {"event-one": "logical-one"})
    assert normalized[0] == messages[0]
    content = json.loads(normalized[1]["content"])
    assert content == {"source_ref": "logical-one", "content": "event-one@2"}


def test_alternative_baselines_select_their_own_context_without_consolidation(tmp_path):
    ports = Ports(RequestCache(tmp_path / "requests.sqlite3"))
    turns = (
        Turn("a", "s1", "user", "TEST telescope amber", "2020", True),
        Turn("b", "s2", "assistant", "TEST telescope copper", "2021"),
    )
    case = Case("TEST-case", "single-session-user", "TEST telescope", "2022", "amber", ("s1",), turns)
    for method in ("full-context", "naive-rag"):
        context, score, _ = alternative_context(case, ports, method)
        assert "amber" in context and "answer" not in context
        assert score["turn_recall_all"] and score["session_recall_all"]
    assert set(ports.cache.operations) == {"query_embedding", "document_embedding"}


def test_live_routes_require_exact_explicit_approval(tmp_path):
    config = {
        "weights": "TEST",
        "chat": {"endpoint": "http://127.0.0.1:1"},
        "embedding": {"endpoint": "http://127.0.0.1:2"},
    }
    with pytest.raises(ValueError, match="endpoint_not_explicitly_approved"):
        Ports(RequestCache(tmp_path / "requests.sqlite3"), config, approved=(), ledger_root=tmp_path)


def test_longmemeval_keeps_assistant_role_and_answer_labels(tmp_path):
    row = {
        "question_id": "TEST_abs",
        "question_type": "single-session-user",
        "question": "TEST question",
        "question_date": "2023/05/20 (Sat) 03:00",
        "answer": "Unknown",
        "answer_session_ids": [],
        "haystack_dates": ["2023/05/20 (Sat) 02:00"],
        "haystack_session_ids": ["session"],
        "haystack_sessions": [[{"role": "assistant", "content": "TEST answer", "has_answer": True}]],
    }
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps([row]), encoding="utf-8")
    case = longmemeval(path)[0]
    assert case.category == "abstention"
    assert case.turns[0].role == "assistant" and case.turns[0].answer
    assert LOCOMO_CATEGORIES == {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


def test_translation_validation_preserves_metadata_and_evidence():
    source = {
        "question_id": "TEST",
        "question": "What color?",
        "answer": "Blue",
        "answer_session_ids": ["s"],
        "question_date": "2020",
        "haystack_dates": ["2019"],
        "haystack_session_ids": ["s"],
        "haystack_sessions": [[{"role": "user", "content": "The color is blue.", "has_answer": True}]],
    }
    translated = deepcopy(source)
    translated.update(
        question="什么颜色？",
        answer="蓝色",
        alignments=[{"session_id": "s", "turn_index": 0, "source_quote": "blue", "translated_quote": "蓝色"}],
    )
    translated["haystack_sessions"][0][0]["content"] = "颜色是蓝色。"
    assert validate(source, translated) == []
    changed = deepcopy(translated)
    changed["haystack_sessions"][0][0]["role"] = "assistant"
    assert "turn_metadata:s:0" in validate(source, changed)
    changed = deepcopy(translated)
    changed["alignments"][0]["translated_quote"] = "红色"
    assert "target_alignment:s:0" in validate(source, changed)


def test_paired_statistics_require_identical_ids_and_correct_multiplicity():
    before = {str(index): False for index in range(12)}
    after = dict.fromkeys(before, True)
    result = paired_binary(before, after)
    assert result["delta"] == 1 and result["p_value"] < 0.001
    assert result["delta_ci95"] == [1, 1]
    assert holm({"one": 0.001, "two": 0.04, "three": 0.5}) == {"one": True, "two": False, "three": False}
    with pytest.raises(ValueError, match="same nonempty"):
        paired_binary(before, {})


def test_real_worker_settles_all_fake_stages_and_zero_progress_is_not_terminal(tmp_path, monkeypatch):
    ports = Ports(RequestCache(tmp_path / "requests.sqlite3"))
    store = Lab(tmp_path / "isolated", ports, now="2026-01-01T00:00:00Z")
    try:
        store.capture(
            Turn(
                "TEST-pipeline",
                "TEST-session",
                "user",
                "TEST-orchard color amber remains stable.",
                "2026-01-01T00:00:00Z",
            )
        )
        result = store.settle(max_rounds=32, wall_seconds=20)
        assert result["status"] == "complete"
        from scope_recall.core.claims import Qualification

        source = store.core.source_by_event_key(store.context, "TEST-pipeline", 1)
        proposal = {
            "kind": "fact",
            "subject": "TEST-orchard",
            "predicate": "remains",
            "value_text": "stable",
            "conditions": [],
            "statement_kind": "assertion",
            "valid_from": "2026-01-01T00:00:00Z",
            "valid_to": None,
            "evidence_spans": [{"source_ref": source.ref, "source_revision": 1, "quote": source.event["content"]}],
        }
        with store.core.storage.write(store.context) as transaction:
            saved = transaction.claims.append(
                "public",
                proposal,
                Qualification("proposed", "inferred_suggestion", "TEST-candidate"),
                recorded_at=store.clock.utc_now(),
            )
            transaction.candidates.register(saved.ref, saved.revision, observed_at=store.clock.utc_now())
        result = store.settle(max_rounds=32, wall_seconds=20)
        assert result["status"] == "complete"
        assert any(
            kind == "evaluate_candidate" and state == "done" and count for kind, state, _, count in result["work"]
        )
        store.capture(
            Turn(
                "TEST-stalled",
                "TEST-session",
                "user",
                "TEST-meadow color silver remains stable.",
                "2026-01-02T00:00:00Z",
            )
        )
        from types import SimpleNamespace

        monkeypatch.setattr(store.core, "drain_worker", lambda *a, **kw: SimpleNamespace(processed=0))
        stalled = store.settle(max_rounds=2, wall_seconds=20)
        assert stalled["status"] == "round_limit"
        assert any(state == "pending" for _, state, _, _ in stalled["work"])
        ports.model = None
        assert store.settle(max_rounds=2, wall_seconds=20)["status"] == "unavailable"
    finally:
        store.close()


def test_cache_only_worker_miss_cannot_become_an_unavailable_result(tmp_path):
    ports = Ports(RequestCache(tmp_path / "requests.sqlite3", only=True))
    store = Lab(tmp_path / "store", ports, now=_question().at)
    try:
        store.capture(_question().turns[0])
        with pytest.raises(RuntimeError, match="cache_miss"):
            store.settle(max_rounds=2)
    finally:
        store.close()


def test_cache_only_query_miss_cannot_become_a_retrieval_gap(tmp_path, monkeypatch):
    ports = Ports(RequestCache(tmp_path / "requests.sqlite3", only=True))
    store = Lab(tmp_path / "store", ports, now=_question().at)

    def swallowed_query(*args, **kwargs):
        try:
            ports.embedder.embed_query("TEST uncached query")
        except RuntimeError:
            return {"items": [], "gaps": ["vector_unavailable"]}
        raise AssertionError("an empty cache cannot answer this query")

    monkeypatch.setattr(store.core, "recall_packet", swallowed_query)
    try:
        with pytest.raises(RuntimeError, match="cache_miss"):
            store.recall(_question())
    finally:
        store.close()


def test_cache_only_main_rejects_a_swallowed_miss(tmp_path, monkeypatch):
    import run

    data, output = tmp_path / "data", tmp_path / "output"
    _data_manifest(data)
    monkeypatch.setattr(run, "longmemeval", lambda _: [replace(_question(), id=str(i)) for i in range(500)])
    monkeypatch.setattr(run, "official_prompts", lambda _: {"default": "{}{}{}"})

    def swallowed(case, *, ports, **kwargs):
        try:
            ports.cache.call("query_embedding", {}, {}, {}, None)
        except RuntimeError:
            pass
        return {"id": case.id, "category": case.category, "status": "complete", "judge_correct": None}

    monkeypatch.setattr(run, "run_case", swallowed)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--data",
            str(data),
            "--output",
            str(output),
            "--fake",
            "--cache-only",
            "--retrieval-only",
            "--limit",
            "1",
        ],
    )
    with pytest.raises(RuntimeError, match="cache_miss"):
        run.main()
    assert not (output / "results.json").exists()


def test_a_question_without_a_capability_is_never_answered_or_judged(tmp_path, monkeypatch):
    import run

    _stub_lab(monkeypatch, status="unavailable")
    ports = Ports(RequestCache(tmp_path / "requests.sqlite3"))
    row = run.run_case(
        _question(),
        root=tmp_path,
        ports=ports,
        prompts={"default": "{}{}{}"},
        method="scope-recall",
        retrieval_only=False,
    )
    assert row["answer"] is None and row["judge_correct"] is None
    assert "answer" not in ports.cache.operations and "judge" not in ports.cache.operations
    assert row["status"] == "incomplete"


@pytest.mark.parametrize("status", ["failed", "wall_limit", "round_limit", "business_time_limit"])
def test_a_question_is_answered_and_scored_however_its_queue_ended(tmp_path, monkeypatch, status):
    import run

    _stub_lab(monkeypatch, status=status)
    ports = Ports(RequestCache(tmp_path / "requests.sqlite3"))
    row = run.run_case(
        _question(),
        root=tmp_path,
        ports=ports,
        prompts={"default": "{}{}{}"},
        method="scope-recall",
        retrieval_only=False,
    )
    assert row["status"] == "complete" and row["backend_state"]["status"] == status
    assert row["evaluation"]["status"] == "scored"
    assert {"answer", "judge"} <= set(ports.cache.operations)


def test_longmemeval_sorts_sessions_stably_without_reordering_turns(tmp_path):
    row = {
        "question_id": "TEST",
        "question_type": "multi-session",
        "question": "TEST?",
        "question_date": "2023/05/20 (Sat) 03:00",
        "answer": "TEST",
        "answer_session_ids": [],
        "haystack_session_ids": ["late", "early-a", "early-b"],
        "haystack_dates": ["2023/05/20 (Sat) 02:00", "2023/05/19 (Fri) 02:00", "2023/05/19 (Fri) 02:00"],
        "haystack_sessions": [
            [{"role": "user", "content": "late"}],
            [{"role": "assistant", "content": "first"}, {"role": "user", "content": "second"}],
            [{"role": "user", "content": "tie"}],
        ],
    }
    path = tmp_path / "sessions.json"
    path.write_text(json.dumps([row]), encoding="utf-8")
    assert [turn.key for turn in longmemeval(path)[0].turns] == ["early-a:0", "early-a:1", "early-b:0", "late:0"]


def test_settle_checks_the_deadline_after_a_batch_and_passes_remaining_budget(monkeypatch):
    import lab

    current, budgets = [0.0], []
    monkeypatch.setattr(lab.time, "monotonic", lambda: current[0])
    monkeypatch.setattr(lab.time, "perf_counter", lambda: current[0])

    def batch(*args, **kwargs):
        budgets.append(kwargs["remaining_seconds"])
        current[0] += 50
        return SimpleNamespace(processed=1)

    store = object.__new__(Lab)
    store.maintain_vectors = lambda **kwargs: None
    store.core, store.context = SimpleNamespace(drain_worker=batch), None
    store.ports = SimpleNamespace(model=None, cache=SimpleNamespace(raise_if_missing=lambda: None))
    store.embed = store.purge = None
    store.state = lambda: {"work": [], "candidates": [], "phases": {}, "next_at": None}
    result = store.settle(wall_seconds=1)
    assert result["status"] == "wall_limit"
    assert 0 < budgets[0] <= 1


def test_settle_starts_the_next_pass_after_a_pass_runs_out_of_time():
    from scope_recall.contracts import ContractError

    passes = []

    def batch(*args, **kwargs):
        passes.append(kwargs["remaining_seconds"])
        if len(passes) == 1:
            raise ContractError("DEADLINE_EXCEEDED")
        return SimpleNamespace(processed=1)

    store = object.__new__(Lab)
    store.maintain_vectors = lambda **kwargs: None
    store.core, store.context = SimpleNamespace(drain_worker=batch), None
    store.ports = SimpleNamespace(model=None, cache=SimpleNamespace(raise_if_missing=lambda: None))
    store.embed = store.purge = None
    store.state = lambda: {
        "work": [("consolidate", "leased" if len(passes) < 2 else "done", None, 1)],
        "candidates": [],
        "phases": {},
        "next_at": None,
    }
    assert store.settle(wall_seconds=60)["status"] == "complete"
    assert len(passes) == 2

    def refused(*args, **kwargs):
        raise ContractError("STORAGE_UNAVAILABLE")

    store.core = SimpleNamespace(drain_worker=refused)
    with pytest.raises(ContractError, match="STORAGE_UNAVAILABLE"):
        store.settle(wall_seconds=60)


def test_lab_deadlines_use_real_time_while_business_dates_are_injected(tmp_path):
    store = Lab(tmp_path / "store", Ports(RequestCache(tmp_path / "cache.sqlite3")), now="2020-01-01T00:00:00Z")
    try:
        assert store.clock.monotonic() > 1
        assert store.clock.utc_now() == "2020-01-01T00:00:00Z"
    finally:
        store.close()


def test_compatibility_fingerprint_checks_actual_source_content(tmp_path):
    sample, path = _sample(tmp_path / "sample")
    before = sample.fingerprint(path)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE source_events SET content='' WHERE content IS NOT NULL")
    assert sample.fingerprint(path)["source_events"] != before["source_events"]


def test_compatibility_fingerprint_checks_required_work_states(tmp_path):
    sample, path = _sample(tmp_path / "sample")
    before = sample.fingerprint(path)
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE work_items SET state='done' WHERE state='failed'")
    assert sample.fingerprint(path) != before


def test_compatibility_rejects_integrity_errors(tmp_path, monkeypatch):
    sample, _ = _sample(tmp_path / "sample")
    original = sample.fingerprint

    def corrupt(path):
        result = original(path)
        if Path(path).name == "memory.sqlite3":
            result["integrity"] = "TEST-corrupt-page"
        return result

    monkeypatch.setattr(sample, "fingerprint", corrupt)
    assert sample.verify(tmp_path / "sample")["passed"] is False


def test_each_compatibility_verification_uses_the_original_snapshot(tmp_path):
    sample, path = _sample(tmp_path / "sample")
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA user_version=1111")
    first = sample.verify(tmp_path / "sample")
    second = sample.verify(tmp_path / "sample")
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1111
    assert first["passed"] and second["passed"]
    assert first["validation_path"] != second["validation_path"]


@pytest.mark.parametrize("method", ["scope-recall", "full-context", "naive-rag"])
def test_question_date_is_in_each_answer_prompt_and_its_cache_key(tmp_path, monkeypatch, method):
    import run

    _stub_lab(monkeypatch)
    ports = Ports(RequestCache(tmp_path / "requests.sqlite3"))
    first = run.run_case(
        _question(), root=tmp_path, ports=ports, prompts={"default": "{}{}{}"}, method=method, retrieval_only=False
    )
    second_case = replace(_question(), at="2020-03-01T00:00:00Z")
    second = run.run_case(
        second_case, root=tmp_path, ports=ports, prompts={"default": "{}{}{}"}, method=method, retrieval_only=False
    )
    with sqlite3.connect(ports.cache.path) as connection:
        requests = [
            row[0]
            for row in connection.execute('SELECT request FROM responses WHERE request LIKE \'%"operation":"answer"%\'')
        ]
    assert any(_question().at in request for request in requests)
    assert any(second_case.at in request for request in requests)
    assert first["answer_prompt_sha256"] != second["answer_prompt_sha256"]


@pytest.mark.parametrize("filename", ["longmemeval_s_cleaned.json", "lme-evaluate-qa.py.txt"])
def test_runner_checks_frozen_input_hashes_before_loading(tmp_path, monkeypatch, filename):
    import run

    data = tmp_path / "data"
    _data_manifest(data)
    (data / filename).write_text("changed", encoding="utf-8")
    monkeypatch.setattr(run, "longmemeval", lambda _: pytest.fail("unverified data reached the adapter"))
    monkeypatch.setattr(sys, "argv", ["run.py", "--data", str(data), "--output", str(tmp_path / "output"), "--fake"])
    with pytest.raises(ValueError, match="sha256"):
        run.main()


def test_downloader_refuses_an_existing_unverified_or_changed_file(tmp_path):
    from download_data import acquire

    path = tmp_path / "corpus.json"
    path.write_text("TEST local content", encoding="utf-8")
    with pytest.raises(ValueError, match="unverified|sha256"):
        acquire("https://example.invalid/corpus.json", path)
    records = {
        "corpus": {
            "file": path.name,
            "url": "https://example.invalid/corpus.json",
            "sha256": hashlib.sha256(b"frozen").hexdigest(),
        }
    }
    (tmp_path / "datasets-manifest.json").write_text(json.dumps(records), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        acquire(records["corpus"]["url"], path)


def test_local_scores_cover_refusal_and_normalized_fact_answers():
    import scoring

    refusal = scoring.score_local("locomo", "adversarial", "unused distractor", "It is not mentioned.")
    fact = scoring.score_local(
        "factconsolidation",
        "multi-hop",
        json.dumps([["The Hague"], ["Den Haag"]]),
        "Reasoning first\nAnswer: It is THE HAGUE.",
    )
    assert refusal["score"] == 1 and refusal["metric"] == "abstention"
    assert fact["score"] == 1 and fact["metric"] == "substring_exact_match"
    assert scoring.score_local("unknown", "unknown", "gold", "answer")["status"] == "unsupported"


@pytest.mark.parametrize("category", ["single-hop", "temporal", "open-domain", "multi-hop"])
def test_locomo_lexical_scores_or_explicit_missing_dependency(category):
    import scoring

    result = scoring.score_local(
        "locomo", category, "running cats; ignored" if category == "open-domain" else "running cats", "A running cat"
    )
    if importlib.util.find_spec("nltk") is None:
        assert result["status"] == "unsupported" and result["reason"] == "nltk_required"
    else:
        assert result["status"] == "scored" and result["score"] == 1


def test_score_summary_counts_only_selected_complete_questions():
    import scoring

    rows = [
        {
            "id": "one",
            "category": "single-hop",
            "evaluation": {"status": "scored", "metric": "substring_exact_match", "score": 1},
        }
    ]
    result = scoring.summarize(rows, [{"id": "two", "category": "single-hop"}])
    assert result["status"] == "incomplete" and result["score"] is None
    assert result["categories"]["single-hop"]["selected"] == 2
    assert result["categories"]["single-hop"]["scored"] == 1
    assert result["categories"]["single-hop"]["mean_score"] == 1


@pytest.mark.parametrize(
    "field,value",
    [("platform", "different"), ("cpu", "different"), ("logical_cpus", 64), ("physical_memory_bytes", 999)],
)
def test_frozen_performance_rejects_changed_hardware(tmp_path, monkeypatch, field, value):
    import performance

    facts = {
        "platform": "TEST",
        "cpu": "TEST",
        "logical_cpus": 2,
        "physical_memory_bytes": 1000,
        "disk": {"total": 3000, "used": 1000, "free": 2000},
        "observed_at": "first",
    }
    monkeypatch.setattr(performance, "machine", lambda _: deepcopy(facts))
    performance.freeze(tmp_path)
    facts[field] = value
    with pytest.raises(ValueError, match="frozen conditions differ"):
        performance.freeze(tmp_path)


def test_partition_protocol_name_is_neutral():
    cases = [replace(_question(), id=str(i)) for i in range(500)]
    assert fixed_splits(cases)["method"] == "sha256(memory-evaluation-split/1:42:question_id)"


def test_paired_comparison_reads_result_files_and_rejects_different_questions(tmp_path):
    import paired_statistics

    before = {
        "mode": "live",
        "dataset": "longmemeval",
        "models": {},
        "dataset_manifest": {},
        "results": [{"id": str(i), "category": "single-session-user", "judge_correct": False} for i in range(12)],
    }
    after = deepcopy(before)
    for row in after["results"]:
        row["judge_correct"] = True
    paths = [tmp_path / name for name in ("before.json", "after.json")]
    for path, result in zip(paths, (before, after), strict=True):
        path.write_text(json.dumps(result), encoding="utf-8")
    result = paired_statistics.compare_reports(*paths)
    assert result["overall"]["n"] == 12 and result["overall"]["delta"] == 1
    assert result["categories"]["single-session-user"]["delta"] == 1
    after["results"].pop()
    paths[1].write_text(json.dumps(after), encoding="utf-8")
    with pytest.raises(ValueError, match="question"):
        paired_statistics.compare_reports(*paths)


def test_documented_commands_include_cached_splits_and_file_comparison():
    text = (HERE.parents[1] / "docs/benchmarks.md").read_text(encoding="utf-8")
    assert all(
        token in text
        for token in (
            "--cache ",
            "--cache-only",
            "--split regression",
            "--split sealed",
            "paired_statistics.py --before",
        )
    )


def test_incomplete_cli_report_excludes_answers_and_full_scores(tmp_path, monkeypatch):
    import run

    data, output = tmp_path / "data", tmp_path / "output"
    _data_manifest(data)
    _stub_lab(monkeypatch, status="unavailable")
    monkeypatch.setattr(run, "longmemeval", lambda _: [replace(_question(), id=str(i)) for i in range(500)])
    monkeypatch.setattr(run, "official_prompts", lambda _: {"default": "{}{}{}"})
    monkeypatch.setattr(sys, "argv", ["run.py", "--data", str(data), "--output", str(output), "--fake", "--limit", "1"])
    with pytest.raises(SystemExit) as error:
        run.main()
    assert error.value.code == 1
    report = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert report["results"] == [] and len(report["incomplete_results"]) == 1
    assert report["scoring"]["status"] == "incomplete" and report["accuracy"] is None
    assert report["cache"]["operations"] == {}


@pytest.mark.parametrize(
    "dataset,category,gold,metric",
    [
        ("locomo", "adversarial", "", "abstention"),
        ("factconsolidation", "single-hop", '["amber"]', "substring_exact_match"),
    ],
)
def test_runner_uses_local_dataset_scoring_without_a_model_judge(tmp_path, dataset, category, gold, metric):
    import run

    ports = Ports(RequestCache(tmp_path / "cache.sqlite3"))
    case = replace(_question(), category=category, gold=gold)
    row = run.run_case(
        case, root=tmp_path, ports=ports, prompts={}, method="full-context", retrieval_only=False, dataset=dataset
    )
    assert row["evaluation"]["status"] == "scored" and row["evaluation"]["metric"] == metric
    assert set(ports.cache.operations) == {"answer"}


def test_missing_lexical_dependency_is_explicitly_unsupported(monkeypatch):
    import scoring

    def missing(_):
        raise ImportError("TEST missing benchmark dependency")

    monkeypatch.setattr(scoring, "_stem_tokens", missing)
    result = scoring.score_local("locomo", "single-hop", "TEST gold", "TEST answer")
    assert result == {"status": "unsupported", "metric": "stemmed_f1", "reason": "nltk_required"}


def test_performance_freeze_allows_only_volatile_observation_changes(tmp_path, monkeypatch):
    import performance

    facts = {
        "platform": "TEST",
        "cpu": "TEST",
        "logical_cpus": 2,
        "physical_memory_bytes": 1000,
        "disk": {"total": 3000, "used": 1000, "free": 2000},
        "observed_at": "first",
    }
    monkeypatch.setattr(performance, "machine", lambda _: deepcopy(facts))
    first = performance.freeze(tmp_path)
    facts.update(observed_at="second", disk={"total": 3000, "used": 1500, "free": 1500})
    assert performance.freeze(tmp_path) == first
    facts["disk"]["total"] += 1
    with pytest.raises(ValueError, match="frozen conditions differ"):
        performance.freeze(tmp_path)


def test_paired_cli_writes_offline_retrieval_comparisons(tmp_path):
    import paired_statistics

    paths = [tmp_path / name for name in ("before.json", "after.json")]
    for path, value in zip(paths, (False, True), strict=True):
        report = {
            "mode": "fake-smoke",
            "results": [
                {"id": "TEST-one", "category": "single-session-user", "retrieval": {"turn_recall_all": value}},
                {"id": "TEST-unlabeled", "category": "abstention", "retrieval": {"turn_recall_all": None}},
            ],
        }
        path.write_text(json.dumps(report), encoding="utf-8")
    output = tmp_path / "comparison.json"
    paired_statistics.main(
        ["--before", str(paths[0]), "--after", str(paths[1]), "--output", str(output), "--metric", "turn_recall_all"]
    )
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["overall"]["n"] == 1 and result["overall"]["delta"] == 1
    assert result["unlabeled_question_ids"] == ["TEST-unlabeled"]
    with pytest.raises(ValueError, match="complete_live"):
        paired_statistics.compare_reports(*paths)


def test_local_scoring_does_not_claim_a_model_judge_prompt(tmp_path, monkeypatch):
    import run

    data, output = tmp_path / "data", tmp_path / "output"
    data.mkdir()
    source = data / "Conflict_Resolution-00000-of-00001.parquet"
    source.write_bytes(b"TEST adapter fixture")
    manifest = {
        "memoryagentbench": {
            "files": [{"file": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}]
        }
    }
    (data / "datasets-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(
        run, "factconsolidation", lambda _: [replace(_question(), category="single-hop", gold='["amber"]')]
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run.py",
            "--data",
            str(data),
            "--output",
            str(output),
            "--dataset",
            "factconsolidation",
            "--method",
            "full-context",
            "--fake",
        ],
    )
    run.main()
    report = json.loads((output / "results.json").read_text(encoding="utf-8"))
    assert report["official_judge_prompts_sha256"] is None
    assert report["results"][0]["evaluation"]["metric"] == "substring_exact_match"


def test_live_routes_price_every_model_and_refuse_a_missing_price():
    free = {"input_usd_per_million": "0", "output_usd_per_million": "0"}
    embedding = {"input_usd_per_million": "0.20", "output_usd_per_million": "0"}
    with pytest.raises(ValueError, match="route_pricing_missing:TEST-embedding"):
        route_pricing({"pricing": {"TEST-chat": free}}, frozenset({"TEST-chat", "TEST-embedding"}))
    prices = route_pricing(
        {"pricing": {"TEST-chat": free, "TEST-embedding": embedding}}, frozenset({"TEST-chat", "TEST-embedding"})
    )
    assert prices["TEST-chat"].charge_micro_usd(1_000_000, 1_000_000) == 0
    assert prices["TEST-embedding"].charge_micro_usd(1_000_000, 0) == 200_000


def test_live_ports_create_their_budget_ledger(tmp_path):
    price = {"input_usd_per_million": "0", "output_usd_per_million": "0"}
    chat = "http://127.0.0.1:9/v1/chat/completions"
    embed = "https://example.invalid/v1beta/models/TEST-embedding:batchEmbedContents"
    config = {
        "weights": "TEST-weights",
        "chat": {
            "model": "TEST-chat",
            "endpoint": chat,
            "credential_env": "TEST_UNUSED",
            "output_limit_field": "max_tokens",
            "max_output_tokens": 16,
            "temperature": 0.0,
            "thinking": None,
        },
        "embedding": {
            "credential_env": "TEST_UNUSED",
            "model": "TEST-embedding",
            "endpoint": embed,
            "dimensions": 8,
            "dialect": "gemini",
        },
        "pricing": {"TEST-chat": price, "TEST-embedding": price},
    }
    Ports(RequestCache(tmp_path / "cache.sqlite3"), config, approved=(chat, embed), ledger_root=tmp_path)
    with sqlite3.connect(tmp_path / "model-ledger.sqlite3") as connection:
        assert connection.execute("SELECT count(*) FROM requests").fetchone()[0] == 0


def test_evaluator_requests_send_the_history_unchanged_and_wait_the_answer_budget(monkeypatch):
    import ports as ports_module

    sent = {}

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps({"choices": [{"message": {"content": "TEST answer"}}]}).encode()

    def fake_urlopen(request, timeout):
        sent.update(body=json.loads(request.data), timeout=timeout, auth=request.get_header("Authorization"))
        return Reply()

    monkeypatch.setattr(ports_module.urllib.request, "urlopen", fake_urlopen)
    route = {
        "model": "TEST-chat",
        "endpoint": "http://127.0.0.1:9/v1/chat/completions",
        "credential_env": "TEST_UNUSED",
        "output_limit_field": "max_tokens",
        "max_output_tokens": 16,
        "temperature": 0.0,
        "thinking": None,
    }
    history = [{"role": "user", "content": 'TEST config line: api_key: "TEST-not-a-real-key-0123456789"'}]
    assert ports_module.EvaluatorChat(route).complete(history) == "TEST answer"
    assert sent["body"]["messages"] == history and sent["body"]["max_tokens"] == 16
    assert sent["timeout"] == ports_module.ANSWER_SECONDS >= 600 and sent["auth"] is None


def test_judge_label_follows_the_official_rule():
    from run import judge_label

    assert judge_label("Yes.") is True
    assert judge_label("yes, the response is correct") is True
    assert judge_label("No") is False


def test_packet_context_renders_each_injection_format_from_the_same_packet():
    """raw keeps the earlier measurement; the other styles are what a host would receive for the same recall."""
    from run import packet_context
    from scope_recall.core import injection_format
    from scope_recall.core.recall_budget import canonical_render_json

    claim = json.dumps({"subject": "TEST owner", "predicate": "prefers", "value_text": "TEST green tea"})
    item = dict(
        ref="claim:TEST-1",
        revision=2,
        evidence_refs=["source:TEST-9@1"],
        kind="claim",
        temporal_status="current",
        origin="owner",
        occurred_at="2026-01-02T03:04:05Z",
        content=claim,
    )
    packet = {"items": [item], "gaps": ["TEST-gap"]}
    assert packet_context(packet, "raw") == json.dumps(packet, ensure_ascii=False)
    assert packet_context(packet, "json") == canonical_render_json(packet)
    for style in ("compact", "outline"):
        text = packet_context(packet, style)
        assert text == injection_format.question(packet, style)
        assert text.startswith(f"Recalled memory ({style};") and "TEST green tea" in text and "claim:TEST-1@2" in text
    assert len(packet_context(packet, "compact")) < len(packet_context(packet, "json"))


def test_a_failed_question_is_recorded_and_the_split_continues():
    from run import isolated

    def broken(_case):
        raise RuntimeError("TEST transport closed")

    row = isolated(broken, _question(), cache_only=False)
    assert row["status"] == "failed" and "TEST transport closed" in row["error"]
    assert row["error_at"][-1].startswith("test_public_bench.py:") and row["error_at"][-1].endswith(" broken")
    with pytest.raises(RuntimeError):
        isolated(broken, _question(), cache_only=True)


@pytest.mark.parametrize("abort", [False, True])
def test_fixture_writer_restores_policy_and_publishes_before_reads(tmp_path, abort):
    """Disposable writes must not leak relaxed durability or pending WAL work into measurements."""
    from performance import seed_writes

    path = tmp_path / "TEST-seed.sqlite3"
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE synthetic(value TEXT)")
        settings = tuple(
            connection.execute("PRAGMA " + name).fetchone()[0] for name in ("synchronous", "wal_autocheckpoint")
        )
        try:
            with seed_writes(connection):
                assert connection.execute("PRAGMA synchronous").fetchone()[0] == 0
                assert connection.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 0
                connection.execute("INSERT INTO synthetic VALUES ('TEST-value')")
                if abort:
                    raise RuntimeError("TEST interrupted fixture")
        except RuntimeError as exc:
            assert abort and str(exc) == "TEST interrupted fixture"
        assert not connection.in_transaction
        assert (
            tuple(connection.execute("PRAGMA " + name).fetchone()[0] for name in ("synchronous", "wal_autocheckpoint"))
            == settings
        )
        with sqlite3.connect(path) as reader:
            assert reader.execute("SELECT value FROM synthetic").fetchall() == ([] if abort else [("TEST-value",)])
        if not abort:
            assert path.with_name(path.name + "-wal").stat().st_size == 0
    finally:
        connection.close()


@pytest.mark.parametrize("fixture_name", ["performance", "realistic_distribution"])
def test_scale_fixture_uses_mapped_backend_without_legacy_sdk_or_embedding_requests(
    tmp_path, monkeypatch, fixture_name
):
    """Synthetic scale preparation works with the base backend and no embedding capability."""
    fixture = importlib.import_module(fixture_name)

    def forbidden(*args, **kwargs):
        raise AssertionError("TEST fixture seeding must not request embeddings")

    cache = RequestCache(tmp_path / "cache.sqlite3")
    ports = Ports(cache)
    monkeypatch.setattr(ports.embedder, "embed_source", forbidden)
    monkeypatch.setattr(ports.embedder, "embed_query", forbidden)
    monkeypatch.setitem(sys.modules, "lancedb", None)
    lab = Lab(
        tmp_path / "TEST-scale",
        ports,
        now="2020-01-01T00:00:00Z",
        scopes=fixture.SCOPES,
        installation_kind="shared" if fixture_name == "realistic_distribution" else "local",
    )
    try:
        connection = lab.companion._conn
        policy = tuple(
            connection.execute("PRAGMA " + name).fetchone()[0] for name in ("synchronous", "wal_autocheckpoint")
        )
        upsert = lab.companion.upsert_records

        def seed_batch(rows):
            assert connection.execute("PRAGMA synchronous").fetchone()[0] == 0
            assert connection.execute("PRAGMA wal_autocheckpoint").fetchone()[0] == 0
            return upsert(rows)

        monkeypatch.setattr(lab.companion, "upsert_records", seed_batch)
        refs = ["event-" + hashlib.sha256(f"TEST-scale:{i}".encode()).hexdigest() for i in range(32)]
        result = fixture.seed_vectors(lab, refs)
        assert lab.companion.count_rows() == 32
        if fixture_name == "performance":
            assert result["rows"] == 32
            assert result["vector_runtime"]["cache_ready"]
            assert result["vector_runtime"]["engine"] == "numpy-exact"
        else:
            assert result is None
            assert lab.companion.diagnostics()["cache_ready"]
            assert lab.companion.diagnostics()["engine"] == "numpy-exact"
        assert (
            tuple(connection.execute("PRAGMA " + name).fetchone()[0] for name in ("synchronous", "wal_autocheckpoint"))
            == policy
        )
        with sqlite3.connect(cache.path) as connection:
            assert connection.execute("SELECT count(*) FROM responses").fetchone()[0] == 0
    finally:
        lab.close()


def test_realistic_fixture_preserves_aggregate_histograms(tmp_path):
    from realistic_distribution import NOW, SCOPES, seed_claims, seed_relations, seed_sources, source_population

    lab = Lab(
        tmp_path / "realistic",
        Ports(RequestCache(tmp_path / "requests.sqlite3")),
        now=NOW,
        scopes=SCOPES,
        installation_kind="shared",
    )
    try:
        stats = seed_claims(lab, seed_sources(lab, 3000))
        relations = seed_relations(lab)
        assert relations["pressure_members"] == 2999
        assert relations["pressure_dependencies"] > 0
        with sqlite3.connect(lab.core.storage.path) as conn:
            assert conn.execute("SELECT count(*) FROM episode_events").fetchone()[0] == 3000
            assert conn.execute("SELECT count(*) FROM source_events WHERE length(content)>2000").fetchone()[0] == int(
                (source_population(3000)[0] > 2000).sum()
            )
            assert conn.execute("SELECT count(*) FROM source_events WHERE segment_total=3").fetchone()[0] > 0
            assert conn.execute("SELECT count(*) FROM claims").fetchone()[0] == 27951
            assert conn.execute("SELECT count(*) FROM claim_versions").fetchone()[0] == 51612
            assert conn.execute("SELECT count(DISTINCT scope_id) FROM claims").fetchone()[0] == 31
            assert dict(conn.execute("SELECT state,count(*) FROM claim_versions GROUP BY state")) == {
                "proposed": 44740,
                "active": 3207,
                "retracted": 2786,
                "disputed": 879,
            }
            assert (
                conn.execute(
                    "SELECT count(*) FROM claim_versions WHERE json_array_length(payload_json,'$.conditions')>0"
                ).fetchone()[0]
                == 33631
            )
            assert conn.execute("SELECT count(*) FROM claim_lexical_heads WHERE is_simple=1").fetchone()[0] == 1718
            assert (
                conn.execute(
                    "SELECT count(DISTINCT json_extract(payload_json,'$.subject')) FROM claim_versions"
                ).fetchone()[0]
                == 12386
            )
        assert stats["versions"] == 51612
    finally:
        lab.close()


def test_simple_scale_fixture_projects_bulk_claim_writes(tmp_path):
    from performance import NOW, SCOPES, seed_truth

    lab = Lab(tmp_path / "simple", Ports(RequestCache(tmp_path / "requests.sqlite3")), now=NOW, scopes=SCOPES)
    try:
        seed_truth(lab, 100)
        with sqlite3.connect(lab.core.storage.path) as conn:
            assert not conn.execute("SELECT 1 FROM claim_lexical_dirty").fetchone()
            assert (
                conn.execute("SELECT count(*) FROM claim_lexical_heads").fetchone()[0]
                == conn.execute("SELECT count(*) FROM claims").fetchone()[0]
            )
    finally:
        lab.close()


def test_scenario_spec_covers_every_definition_and_fixed_short_prompts():
    """The comparison uses one fixture and never loses an acceptance scenario."""
    from scenario_checks import CHECKS

    fixture = json.loads((HERE / "scenarios_fixture.json").read_text(encoding="utf-8"))
    rows = fixture["checks"]
    assert len({row["id"] for row in rows}) == len(rows)
    assert {row["id"].split(".")[0] for row in rows} == set(CHECKS)
    assert {"按这个写", "好的", "继续"} <= set(fixture["unrelated_prompts"])
    assert len({item["subject"] for item in fixture["distractors"]}) == 6
    assert all(row["definition"] and row["method"] and row["criterion"] for row in rows)


def test_scenario_clock_uses_queue_ordering_format_and_real_deadlines():
    """Business-time scheduling compares canonical UTC stamps lexically."""
    from scenario_store import Clock

    clock = Clock()
    before = clock.utc_now()
    # Advancing business time must not replace the real deadline clock.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("scenario_store.time.monotonic", lambda: 37.0)
        assert clock.monotonic() == 37.0
        clock.advance(900)
        assert clock.monotonic() == 37.0
    assert before.endswith("Z") and clock.utc_now().endswith("Z")
    assert clock.utc_now() > before


@pytest.mark.parametrize("rounds,expected", [(None, 8), (2, 2)])
def test_scenario_drain_waits_for_ready_work_or_an_explicit_observation_limit(rounds, expected):
    """Ready work outlives six passes; explicit observations leave it inspectable."""
    from scenario_model import drain

    passes = []

    def work(*args, **kwargs):
        passes.append(kwargs)
        return "TEST worker checkpoint"

    pending = [dict(work_type="consolidate", state="pending", available_at="2020", last_error_code=None)]
    scenes = SimpleNamespace(
        core=SimpleNamespace(drain_worker=work),
        context=lambda: None,
        clock=SimpleNamespace(utc_now=lambda: "2021"),
        rows=lambda sql: pending if len(passes) < 8 else [],
    )
    evidence = drain(scenes, SimpleNamespace(calls=[]), rounds=rounds)
    assert len(passes) == len(evidence["receipts"]) == expected
    assert evidence["pending"] == (pending if rounds is not None else [])


@pytest.mark.parametrize("queued_reply", [False, True])
def test_scenario_worker_port_runs_adoption_without_external_services(tmp_path, monkeypatch, queued_reply):
    """A source-bound confirmation crosses the real hook and worker stages."""
    from scenario_model import FixtureModel, drain
    from scenario_store import ScenarioStore
    from scope_recall.core import capture_inbox

    scenes = ScenarioStore(tmp_path / "TEST-scenario-adoption")
    try:
        session = scenes.hook("codex", "TEST 配置重启策略，请给两个方案。")["session"]
        scenes.flush_captures(session=session)
        scenes.clock.advance(1)
        with monkeypatch.context() as capture:
            if queued_reply:
                capture.setattr(capture_inbox, "fits", lambda *args, **kwargs: False)
            reply = scenes.hook(
                "codex",
                "",
                session=session,
                event="Stop",
                last_assistant_message=("方案一：直接覆盖配置。\n\n方案二：先备份配置，再平滑重启，失败时恢复备份。"),
            )
        if queued_reply:
            assert reply["diagnostics"]["capture_durability"] == "queued"
        scenes.flush_captures(session=session)
        scenes.clock.advance(1)
        scenes.hook("codex", "好，就用方案二", session=session)
        scenes.flush_captures(session=session)
        model = FixtureModel()
        evidence = drain(scenes, model)
        rows = scenes.rows("SELECT state,payload_json FROM claim_versions")
        assert len(rows) == 1 and rows[0]["state"] == "active", evidence
        payload = json.loads(rows[0]["payload_json"])
        assert "先备份配置" in payload["value_text"]
        assert len(payload["evidence_spans"]) == 2
        assert {"locate_adoption", "describe_adoption", "support"} <= set(model.calls)
    finally:
        scenes.close()


@pytest.mark.parametrize("forced_queue", [False, True])
def test_scenario_late_reply_replays_after_confirmation_consolidated(tmp_path, monkeypatch, forced_queue):
    """A real shared hook resumes adoption when its reply leaves durable ingress late."""
    from scenario_model import FixtureModel, drain
    from scenario_store import ScenarioStore
    from scope_recall.contracts import ContractError
    from scope_recall.core import capture_inbox

    scenes = ScenarioStore(tmp_path / "TEST-late-adoption")
    try:
        session = scenes.hook("codex", "TEST 配置重启策略，请给两个方案。")["session"]
        scenes.flush_captures(session=session)
        scenes.clock.advance(1)
        persist = capture_inbox.record_event

        def busy_reply(*args, **kwargs):
            if any(event["role"] == "assistant" for event in kwargs["_prepared"].events):
                raise ContractError("DEADLINE_EXCEEDED")
            return persist(*args, **kwargs)

        with monkeypatch.context() as capture:
            if forced_queue:
                capture.setattr(capture_inbox, "fits", lambda *args, **kwargs: False)
            else:
                capture.setattr(capture_inbox, "record_event", busy_reply)
            reply = scenes.hook(
                "codex",
                "",
                session=session,
                event="Stop",
                last_assistant_message="方案一：直接覆盖配置。\n\n方案二：先备份配置，再平滑重启，失败时恢复备份。",
            )
        assert reply["diagnostics"]["capture_durability"] == "queued"
        scenes.clock.advance(1)
        scenes.hook("codex", "好，就用方案二", session=session)
        judge = FixtureModel()
        drain(scenes, judge)
        assert scenes.rows("SELECT state FROM work_items WHERE work_type='consolidate' AND state!='done'") == []
        assert scenes.rows("SELECT state FROM claim_versions WHERE state='active'") == []
        scenes.flush_captures(session=session)
        drain(scenes, judge)
        scenes.flush_captures(session=session)
        drain(scenes, judge)
        rows = scenes.rows("SELECT state,payload_json FROM claim_versions")
        assert len(rows) == 1 and rows[0]["state"] == "active"
        assert len(json.loads(rows[0]["payload_json"])["evidence_spans"]) == 2
        assert judge.calls.count("locate_adoption") == 1
    finally:
        scenes.close()


def test_scenario_result_preserves_failures_and_real_machine_requirements():
    """A missing true-host check is never silently counted as a successful flow."""
    from scenarios import Results

    result = Results({"checks": [dict(id="S1.host", definition="host", method="real", criterion="observed")]})
    result.machine("S1.host", "real subprocess unavailable")
    assert result.rows["S1.host"]["status"] == "m6"
    assert result.rows["S1.host"]["classification"] == "real_machine"
    result.record("S1.host", False, {"actual": "missing"})
    assert result.rows["S1.host"]["status"] == "fail"


def test_scenario_brief_accepts_escaped_unicode_without_losing_text():
    """Handoff reports nest JSON strings inside the delivered host briefing."""
    from scenario_store import rendered_contains

    assert rendered_contains(json.dumps({"next_step": "下一步检查配色"}), "下一步检查配色")
    assert not rendered_contains("unrelated text", "下一步检查配色")


@pytest.mark.parametrize("old_false,new_false,expected", [(0, 0, "pass"), (0, 1, "fail"), (2, 1, "pass")])
def test_scenario_comparison_uses_observed_question_rates(old_false, new_false, expected):
    """Paired acceptance fails a regression instead of trusting a runner's marker."""
    from scenario_report import pair

    def report(count):
        common = dict(definition="unrelated", method="same prompts", criterion="no regression", status="comparison")
        return dict(
            fixture_sha256="TEST-same-fixture",
            checks=[
                dict(id="S6.unrelated", actual=dict(false_injections=count, count=48), **common),
                dict(id="S6.compare", actual={}, **common),
            ],
        )

    rows = pair(report(old_false), report(new_false))
    compared = next(row for row in rows if row["id"] == "S6.compare")
    assert compared["current"]["status"] == expected
    assert compared["current"]["actual"]["rate"] == new_false / 48
    assert compared["baseline"]["actual"]["rate"] == old_false / 48


def test_scenario_background_deadline_preserves_the_foreground_window():
    """A normal batch deadline is retained as evidence, while other faults escape."""
    from scenario_scale import bounded_pass
    from scope_recall.contracts import ContractError

    class Core:
        code = "DEADLINE_EXCEEDED"

        def drain_worker(self, *args, **kwargs):
            raise ContractError(self.code)

    scenes = SimpleNamespace(core=Core(), context=lambda: None)
    assert bounded_pass(scenes, None, "TEST-worker", max_items=32) == "bounded_worker_deadline:DEADLINE_EXCEEDED"
    scenes.core.code = "ACCESS_DENIED"
    with pytest.raises(ContractError, match="ACCESS_DENIED"):
        bounded_pass(scenes, None, "TEST-worker", max_items=32)


def test_realistic_fixture_declares_its_synthetic_prefix_geometry(tmp_path):
    from realistic_distribution import synthetic_ports
    from scope_recall.vector.cache import coarse_dimensions

    ports = synthetic_ports(RequestCache(tmp_path / "prefix-requests.sqlite3"))
    lab = Lab(tmp_path / "synthetic-prefix", ports, now="2020-01-01T00:00:00Z")
    try:
        with sqlite3.connect(lab.companion.db_path) as conn:
            descriptor, capabilities = conn.execute("SELECT descriptor,capabilities FROM embedding_spaces").fetchone()
            assert coarse_dimensions(conn, 3072) == 768
        assert json.loads(descriptor)["model"] == "synthetic-prefix"
        assert json.loads(capabilities)["prefix_dimensions"] == [768]
    finally:
        lab.close()


def test_realistic_query_encoder_has_a_nonzero_prefix(tmp_path):
    from realistic_distribution import synthetic_ports

    ports = synthetic_ports(RequestCache(tmp_path / "query-prefix-requests.sqlite3"))
    queries = [f"TESTsubject{i:05d} color amber" for i in range(20)] + ["继续", "？"]
    for query in queries:
        vector = ports.embedder.embed_query(query)
        assert len(vector) == 3072
        assert sum(value * value for value in vector[:768]) > 0, query
        assert sum(value * value for value in vector) == pytest.approx(1.0)


def test_realistic_source_population_preserves_length_and_origin_marginals():
    import math
    from collections import Counter

    from realistic_distribution import source_population

    lengths, origins = source_population(379784)
    expected = [164292, 126855, 36013, 20172, 10131, 8710, 8896, 4074, 641]
    lower = 0
    for count, upper in zip(expected, (100, 300, 1000, 2000, 4000, 8000, 16000, 32000, 65536), strict=True):
        assert sum(lower < int(value) <= upper for value in lengths) == count
        lower = upper
    assert int(sum(lengths)) == 372000000
    ordered = sorted(lengths)
    for quantile, value in ((0.5, 103), (0.75, 256), (0.9, 1846), (0.95, 5237), (0.99, 17150), (0.999, 38772)):
        assert ordered[math.ceil(len(ordered) * quantile) - 1] == value
    assert Counter(origins) == dict(
        imported=286121,
        tool_observation=60588,
        assistant_visible=23536,
        human_direct=7548,
        host_generated=1235,
        memory_reinjection=756,
    )
    assert Counter(origin for length, origin in zip(lengths, origins, strict=True) if length > 4000) == dict(
        imported=635,
        tool_observation=21277,
        memory_reinjection=295,
        human_direct=62,
        assistant_visible=45,
        host_generated=7,
    )


def test_realistic_source_population_scales_reproducibly_and_keeps_long_tool_outputs():
    from realistic_distribution import source_population, source_text

    left, origins = source_population(3000)
    right, repeated = source_population(3000)
    assert list(left) == list(right) and origins == repeated
    assert int(sum(left)) == round(372000000 * 3000 / 379784)
    assert (
        sum(length > 16000 and origin == "tool_observation" for length, origin in zip(left, origins, strict=True)) >= 20
    )
    for index in (0, 299, 2999):
        text = source_text(index, int(left[index]), origins[index])
        assert len(text) == left[index]
        assert f"TESTsubject{index % 12386:05d}" in text


def test_realistic_sources_recall_real_long_tool_payloads(tmp_path):
    from realistic_distribution import NOW, SCOPES, seed_sources

    lab = Lab(
        tmp_path / "long-sources",
        Ports(RequestCache(tmp_path / "long-requests.sqlite3")),
        now=NOW,
        scopes=SCOPES,
        installation_kind="shared",
    )
    try:
        seed_sources(lab, 3000)
        with sqlite3.connect(lab.core.storage.path) as conn:
            assert (
                conn.execute(
                    "SELECT count(*) FROM source_events WHERE origin='tool_observation' AND length(content)>16000"
                ).fetchone()[0]
                >= 20
            )
            assert conn.execute("SELECT max(length(content)) FROM source_events").fetchone()[0] == 65536
    finally:
        lab.close()


def test_realistic_long_tools_share_bounded_task_terms_after_the_evidence_excerpt():
    from realistic_distribution import source_text
    from scope_recall.core.events import lexical_terms

    text = source_text(723, 40000, "tool_observation")
    assert len(text) == 40000
    assert "TESTlongtools" not in text[:1024]
    assert {"testlongtools", "testpayloadresults", "testlonggroup03"} <= set(lexical_terms(text))


def test_latency_pair_rank_observer_uses_each_requests_live_measurement():
    from dataclasses import make_dataclass
    from types import SimpleNamespace

    from latency_pair import observe_ranking

    Candidate = make_dataclass("Candidate", (("ref", str), ("revision", int)))
    candidate = Candidate("event-TEST-long-observer", 1)
    pairs = [(candidate, SimpleNamespace(kind="event", content="x" * 20000))]
    context, transaction = object(), object()
    calls = []

    def rank(objects, ctx, **kwargs):
        calls.append((objects, ctx, kwargs))
        return objects

    pipeline = SimpleNamespace(_rank_hydrated=rank)
    current = {"compare": True}
    observe_ranking(pipeline, lambda: current)
    assert pipeline._rank_hydrated(pairs, context) is pairs
    first = current
    current = {"compare": True}
    assert pipeline._rank_hydrated(pairs, context, tx=transaction) is pairs
    assert calls == [(pairs, context, {}), (pairs, context, {"tx": transaction})]
    for result in (first, current):
        assert result["long_pool_events"] == 1
        assert result["long_pool_characters"] == 20000
        assert result["rank_input_candidates"] == [[{"ref": candidate.ref, "revision": 1}]]


def test_latency_pair_workers_keep_temporary_files_in_the_output_tree(tmp_path, monkeypatch):
    import io
    from types import SimpleNamespace

    import latency_pair

    output = tmp_path / "paired-output"
    output.mkdir()
    launched = []

    def process(_command, **kwargs):
        launched.append(kwargs["env"])
        return SimpleNamespace(stdout=io.StringIO('{"ready": true}\n'))

    monkeypatch.setattr(latency_pair.subprocess, "Popen", process)
    args = SimpleNamespace(data=tmp_path / "data", output=output, before=None, cores=[0], missing_vectors=False)
    _child, error, ready = latency_pair.launch(args, "after")
    try:
        assert ready["ready"]
        assert Path(launched[0]["TEMP"]) == (output / "temp").resolve()
        assert Path(launched[0]["TMP"]) == (output / "temp").resolve()
        assert Path(launched[0]["TEMP"]).is_dir()
    finally:
        error.close()


def test_evaluator_embedding_supports_openai_loopback_without_credentials(tmp_path, monkeypatch):
    import ports as ports_module

    route = {
        "credential_env": None,
        "model": "TEST-local-embed",
        "endpoint": "http://127.0.0.1:18200/v1/embeddings",
        "dimensions": 8,
        "dialect": "openai",
        "query_prefix": "Query: ",
        "document_prefix": "Doc: ",
    }
    calls = []

    def send(request, *, timeout):
        body = json.loads(request.data)
        calls.append((request, body))
        data = [{"index": i, "embedding": [float(i + 1), *([0.0] * 6), 1.0]} for i in range(len(body["input"]))]
        return _JsonResponse({"data": data})

    monkeypatch.setattr(ports_module.urllib.request, "urlopen", send)
    cache = RequestCache(tmp_path / "cache.sqlite3")
    embedder = CachedEmbedder(EvaluatorEmbedding(route), cache, route)
    docs = embedder.embed_texts(["TEST alpha", "TEST beta"], remaining_seconds=15)
    query = embedder.embed_query("TEST gamma")
    assert len(docs) == 2 and len(query) == 8
    assert calls[0][0].get_header("Authorization") is None
    assert calls[0][1]["dimensions"] == 8
    assert calls[0][1]["input"] == ["Doc: TEST alpha", "Doc: TEST beta"]
    assert calls[1][1]["input"] == ["Query: TEST gamma"]


def test_lab_uses_configured_vector_dimensions_and_wires_gatekeeper(tmp_path):
    from scope_recall.runtime.rerank_models import CompositeGatekeeper

    cache = RequestCache(tmp_path / "cache.sqlite3")
    ports = Ports(cache)
    ports.config = {**ports.config, "embedding": {"model": "TEST-local", "dimensions": 1024}}
    gate = CompositeGatekeeper(mode="off")
    store = Lab(tmp_path / "store", ports, now=_question().at, gatekeeper=gate)
    try:
        assert store.companion.dimensions == 1024
        assert store.core.gatekeeper is gate
        assert store.core.recall_pipeline.gatekeeper is gate
        receipt = store.capture(_question().turns[0])
        ref = receipt.event_refs[0].ref
        items = store.retrieved_items({"items": [{"evidence_refs": [f"{ref}@1"], "applicability": "trusted scope"}]})
        assert len(items) == 1
        assert items[0]["turns"] == {"TEST-turn"} and items[0]["sessions"] == {"TEST-session"}
        assert items[0]["is_clue"] is False and items[0]["tokens"] >= 1
    finally:
        store.close()


def test_evidence_metrics_and_retrieval_summary_score_topk_purity_and_abstention():
    import run
    from scoring import summarize_retrieval

    answerable = _question()
    ranked_noise_first = [
        {"turns": {"TEST-other"}, "sessions": {"TEST-s2"}, "tokens": 30, "is_clue": False},
        {"turns": {"TEST-turn"}, "sessions": {"TEST-session"}, "tokens": 10, "is_clue": True},
    ]
    polluted = run.evidence_metrics(
        answerable, {"TEST-other", "TEST-turn"}, {"TEST-s2", "TEST-session"}, items=ranked_noise_first
    )
    assert polluted["precision_at_3"] == 0.5 and polluted["precision_at_6"] == 0.5
    assert polluted["first_gold_rank"] == 2
    assert polluted["noise_above_answer"] is True and polluted["no_noise_above_answer"] is False
    assert polluted["noise_token_ratio"] == 0.75 and polluted["clue_count"] == 1
    assert polluted["clean_abstention"] is None

    abstention = Case(
        "TEST-abs_abs",
        "abstention",
        "Unknown?",
        "2020-02-01T00:00:00Z",
        "unknown",
        (),
        (Turn("TEST-t0", "TEST-s0", "user", "unrelated", "2020-01-01T00:00:00Z", False),),
    )
    clean = run.evidence_metrics(abstention, set(), set(), items=[])
    dirty = run.evidence_metrics(
        abstention, {"TEST-t0"}, {"TEST-s0"}, items=[{"turns": {"TEST-t0"}, "sessions": {"TEST-s0"}, "tokens": 20}]
    )
    assert clean["clean_abstention"] is True and clean["noise_above_answer"] is False
    assert dirty["clean_abstention"] is False and dirty["noise_above_answer"] is True
    summary = summarize_retrieval(
        [
            {"category": "single-session-user", "retrieval": polluted},
            {"category": "abstention", "retrieval": clean},
            {"category": "abstention", "retrieval": dirty},
        ]
    )
    assert summary["overall"]["precision_at_3"] == 0.5
    assert summary["overall"]["clean_abstention"] == 0.5
    assert summary["categories"]["abstention"]["noise_above_answer"] == 0.5


def test_gatekeeper_differs_in_merge_shards_and_paired_statistics_accepts_purity_metrics(tmp_path, monkeypatch):
    import merge_shards
    import paired_statistics

    report, data = _fake_reports(tmp_path, monkeypatch)
    shards = [report(f"g-shard-{k}", "--shard", f"{k}/2", "--gatekeeper", "off") for k in (0, 1)]
    order = json.loads((data / "longmemeval-splits.json").read_text(encoding="utf-8"))["dev"]
    merged = merge_shards.merge(shards, order)
    assert merged["gatekeeper"] == {"mode": "off"}
    assert "retrieval_summary" in merged
    with pytest.raises(ValueError, match="shards_differ:gatekeeper"):
        merge_shards.merge([{**shards[0], "gatekeeper": {"mode": "none"}}, shards[1]], order)

    before_path, after_path, out_path = tmp_path / "b.json", tmp_path / "a.json", tmp_path / "cmp.json"
    base = {
        "dataset": "longmemeval",
        "dataset_manifest": {},
        "models": {},
        "split_manifest_sha256": "s",
        "official_judge_prompts_sha256": "p",
        "questions": 2,
        "incomplete_results": [],
    }
    before_path.write_text(
        json.dumps(
            {
                **base,
                "results": [
                    {"id": "q1", "category": "abstention", "retrieval": {"clean_abstention": False}},
                    {"id": "q2", "category": "abstention", "retrieval": {"clean_abstention": True}},
                ],
            }
        ),
        encoding="utf-8",
    )
    after_path.write_text(
        json.dumps(
            {
                **base,
                "results": [
                    {"id": "q1", "category": "abstention", "retrieval": {"clean_abstention": True}},
                    {"id": "q2", "category": "abstention", "retrieval": {"clean_abstention": True}},
                ],
            }
        ),
        encoding="utf-8",
    )
    paired_statistics.main(
        [
            "--before",
            str(before_path),
            "--after",
            str(after_path),
            "--output",
            str(out_path),
            "--metric",
            "clean_abstention",
        ]
    )
    compared = json.loads(out_path.read_text(encoding="utf-8"))
    assert compared["metric"] == "clean_abstention" and compared["overall"]["wins"] == 1


def test_reuse_stores_replays_recall_without_rebuilding(tmp_path):
    import run
    from cache import RequestCache, digest
    from cases import Case, Turn
    from ports import Ports

    case = Case(
        id="TEST-reuse-1",
        category="single-session-user",
        question="What color is my desk lamp?",
        at="2026-02-01T12:00:00+00:00",
        gold="amber",
        sessions=("s1",),
        turns=(
            Turn("s1:0", "s1", "user", "My desk lamp is amber.", "2026-01-10T10:00:00+00:00", True),
            Turn("s1:1", "s1", "assistant", "Got it, an amber desk lamp.", "2026-01-10T10:00:10+00:00", False),
        ),
    )
    ports = Ports(RequestCache(tmp_path / "cache.sqlite3"))
    stores_root = tmp_path / "run-1" / "stores-1"
    stores_root.mkdir(parents=True)
    first = run.run_case(
        case,
        root=stores_root,
        ports=ports,
        prompts={},
        method="scope-recall",
        retrieval_only=True,
    )
    discovered = run._discover_existing_stores([tmp_path / "run-1"])
    store_key = digest(case.id)[:20]
    assert store_key in discovered
    replayed = run.run_case(
        case,
        root=tmp_path / "unused",
        ports=ports,
        prompts={},
        method="scope-recall",
        retrieval_only=True,
        existing_store=discovered[store_key],
    )
    assert replayed["backend_state"]["reused_store"] is True
    assert replayed["retrieval"] == first["retrieval"]
    assert replayed["retrieval"]["turn_recall"] == 1.0


def test_share_history_stores_settles_identical_history_once(tmp_path):
    import run
    from cache import RequestCache
    from cases import Case, Turn
    from ports import Ports

    turns = (
        Turn("f:0", "row:0", "document", "1. Cobalt runs in Berlin.", "2020-01-01T00:00:00+00:00"),
        Turn("f:1", "row:0", "document", "2. Amber uses Postgres.", "2020-01-01T00:00:01+00:00"),
    )
    c1 = Case("fc-1", "single-hop", "Where does Cobalt run?", "2020-01-02T00:00:00+00:00", '["Berlin"]', (), turns)
    c2 = Case(
        "fc-2", "single-hop", "What database does Amber use?", "2020-01-02T00:00:00+00:00", '["Postgres"]', (), turns
    )
    assert run._history_key(c1) == run._history_key(c2)
    ports = Ports(RequestCache(tmp_path / "cache.sqlite3"))
    stores_root = tmp_path / "run-fc" / "stores-1"
    stores_root.mkdir(parents=True)
    store_dir, admissions, state = run._settle_history_store(c1, root=stores_root, ports=ports, settle_seconds=30)
    assert not admissions and state["status"] == "complete"
    discovered = run._discover_existing_stores([tmp_path / "run-fc"])
    assert run._history_key(c2) in discovered and discovered[run._history_key(c2)] == store_dir
    r1 = run.run_case(
        c1,
        root=tmp_path / "u",
        ports=ports,
        prompts={},
        method="scope-recall",
        retrieval_only=True,
        existing_store=store_dir,
    )
    r2 = run.run_case(
        c2,
        root=tmp_path / "u",
        ports=ports,
        prompts={},
        method="scope-recall",
        retrieval_only=True,
        existing_store=store_dir,
    )
    assert r1["backend_state"]["reused_store"] is True and r2["backend_state"]["reused_store"] is True
    assert r1["status"] == "complete" and r2["status"] == "complete"


def test_select_cases_filters_by_category_and_id_prefix(tmp_path):
    import run
    from cases import Case, Turn

    turn = Turn("f:0", "row:0", "document", "1. Cobalt runs in Berlin.", "2020-01-01T00:00:00+00:00")
    cases = [
        Case("factconsolidation_mh_6k_no0", "multi-hop", "Q1", "2020-01-02T00:00:00+00:00", '["A"]', (), (turn,)),
        Case("factconsolidation_sh_6k_no0", "single-hop", "Q2", "2020-01-02T00:00:00+00:00", '["B"]', (), (turn,)),
        Case("factconsolidation_sh_32k_no0", "single-hop", "Q3", "2020-01-02T00:00:00+00:00", '["C"]', (), (turn,)),
    ]
    selected, _ = run._select_cases("factconsolidation", "all", cases, tmp_path, categories=["single-hop"])
    assert [case.id for case in selected] == ["factconsolidation_sh_6k_no0", "factconsolidation_sh_32k_no0"]
    by_prefix, _ = run._select_cases(
        "factconsolidation",
        "all",
        cases,
        tmp_path,
        id_prefixes=["factconsolidation_mh_6k_", "factconsolidation_sh_6k_"],
    )
    assert [case.id for case in by_prefix] == ["factconsolidation_mh_6k_no0", "factconsolidation_sh_6k_no0"]
