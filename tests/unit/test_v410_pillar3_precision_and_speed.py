"""Regression coverage for recall ranking, prompt bounds, and session reads."""

from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from statistics import median
from threading import Lock
from time import perf_counter
from types import SimpleNamespace

import pytest
from scope_recall.adapters.clients import prompt_recall
from scope_recall.adapters.hermes.prefetch import Prefetch
from scope_recall.core import session_brief, session_injection
from scope_recall.core.recall import MAX_GATEKEEPER_CANDIDATES, _rerank_pairs
from scope_recall.core.recall_budget import event_admission_order
from scope_recall.core.recall_gatekeeper import GatekeeperVerdict, candidate_score_key, query_focused_snippet
from scope_recall.core.retrieval import CandidateRef, RetrievedObject, SearchLimits
from scope_recall.runtime.rerank_models import CompositeGatekeeper

from tests.contract.test_claims import accept, capture, draft
from tests.unit.test_v410_unified_pipeline import RecordingGatekeeper, _store
from tests.v11_support import recall_request, source_event


def test_gatekeeper_reviews_candidate_twelve(tmp_path, monkeypatch):
    batches = []

    def scorer(_query, documents, _remaining):
        batches.append(len(documents))
        return [0.17] * (len(documents) - 1) + [0.93]

    core, ctx = _store(tmp_path, gatekeeper=CompositeGatekeeper(local_scorer=scorer))
    sources = [capture(core, ctx, f"Orchard port note number {i}.") for i in range(MAX_GATEKEEPER_CANDIDATES + 4)]
    candidates = [
        CandidateRef("event", src.ref, 1, "lexical", fusion_score=2.0 - i / 100) for i, src in enumerate(sources)
    ]
    monkeypatch.setattr(core.recall_pipeline, "_rank_hydrated", lambda pairs, *_a, **_kw: pairs)

    def collect(tx, working, *_args, **_kwargs):
        hydrate = core.recall_pipeline.storage_reader.hydrate
        return [(cand, hydrate(tx, cand, working)) for cand in candidates], len(candidates), working

    monkeypatch.setattr(core.recall_pipeline, "_collect_rounds", collect)
    result = core.recall(
        ctx, recall_request(query="Orchard port", mode="current", max_items=MAX_GATEKEEPER_CANDIDATES + 4)
    )
    assert MAX_GATEKEEPER_CANDIDATES == 24
    assert batches == [MAX_GATEKEEPER_CANDIDATES]
    assert result.items[0].ref == sources[MAX_GATEKEEPER_CANDIDATES - 1].ref
    assert result.candidates[0].fusion_score > result.candidates[-1].fusion_score


@pytest.mark.parametrize("automatic", [False, True])
def test_provenance_breaks_close_scores_without_admitting_noise(tmp_path, automatic):
    scores = {"first-hand": 0.80, "structured": 0.80, "retelling": 0.82, "local note": 0.80, "unrelated": 0.24}

    def scorer(_query, documents, _remaining):
        return [next(score for text, score in scores.items() if text in doc) for doc in documents]

    gatekeeper = CompositeGatekeeper(local_scorer=scorer, local_min_score=0.25, local_empty_threshold=0.50)
    core, ctx = _store(tmp_path, gatekeeper=gatekeeper)
    writer = replace(ctx, session_id="TEST-writer")
    first_hand = capture(core, writer, "Orchard deployment port first-hand number is 6432.")
    witness = capture(core, writer, "Orchard deployment port for the structured mirror is 9137.")
    claim = accept(
        core, writer, draft(witness, "9137", subject="Orchard", predicate="deployment port structured mirror")
    )
    assistant = replace(writer, actor_origin="assistant_visible")
    reply = source_event(
        content="Orchard deployment port retelling for another entry.",
        source_event_key="TEST-retelling",
        origin="assistant_visible",
        role="assistant",
    )
    retelling = core.record_event(assistant, reply, scope_id="TEST-scope").event_refs[0]
    local = capture(core, ctx, "Orchard deployment port local note from this session.")
    noise = capture(core, writer, "Orchard deployment port unrelated heading.")

    result = core.recall(ctx, recall_request(query="Orchard deployment port", mode="auto" if automatic else "current"))
    refs = [item.ref for item in result.items]
    for ref in (first_hand.ref, claim.items[0].ref, local.ref):
        assert refs.index(ref) < refs.index(retelling.ref)
    assert refs.index(local.ref) < refs.index(first_hand.ref)
    if automatic:
        assert noise.ref not in refs
    else:
        by_ref = {candidate.ref: candidate.fusion_score for candidate in result.candidates}
        assert by_ref[noise.ref] == 0.24
        assert by_ref[retelling.ref] == pytest.approx(0.81)


@pytest.mark.parametrize(("claim_score", "claim_first"), [(0.147, False), (0.60, False), (0.70, True)])
def test_explicit_packet_promotes_only_a_relevant_claim_near_its_event(tmp_path, claim_score, claim_first):
    def verdict(request, _remaining):
        assert not request.automatic_injection
        return GatekeeperVerdict(
            "test-rerank",
            tuple(candidate.key for candidate in request.candidates),
            scores=tuple(
                (candidate_score_key(candidate.key), claim_score if candidate.kind == "claim" else 0.90)
                for candidate in request.candidates
            ),
        )

    core, ctx = _store(tmp_path, gatekeeper=RecordingGatekeeper(verdict))
    event = capture(core, ctx, "Orchard deployment port is 6432.")
    claim = accept(core, ctx, draft(event, "6432", subject="Orchard", predicate="deployment port")).items[0]
    packet = core.recall_packet(ctx, recall_request(query="Orchard deployment port", mode="current"))
    expected = [claim.ref, event.ref] if claim_first else [event.ref, claim.ref]
    assert [item["ref"] for item in packet["items"]][:2] == expected


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("question", ["顺便问一下，我有多少电脑？", "顺便问一下，我有多少电脑"])
def test_long_log_tail_survives_both_host_request_paths(monkeypatch, wrapped, question):
    log = "2026-01-01 ERROR retry stopped\n" * 2000
    prompt = (f"<pasted_content>{log}</pasted_content>\n" if wrapped else log) + question
    hook = SimpleNamespace(core=SimpleNamespace(), diagnostics=SimpleNamespace(), remaining=lambda _: 1.0, host="codex")
    recall = prompt_recall.PromptRecall(hook)
    monkeypatch.setattr(recall, "_entry_available", lambda *_: True)
    monkeypatch.setattr(recall, "_ensure_deferred_runtime", lambda *_: None)
    monkeypatch.setattr(recall, "_host_entries", lambda *_: ())
    monkeypatch.setattr(prompt_recall, "populate_recall_context_options", lambda *_a, **_kw: None)
    sent = []
    monkeypatch.setattr(recall, "_packet", lambda _ctx, request, *_: (sent.append(request), None))
    monkeypatch.setattr(recall, "_render_packet", lambda *_: {})
    recall.own(None, prompt, "TEST-query", (), 10.0, ())
    adapter = SimpleNamespace(_require_identity=lambda: None, _said_lock=Lock(), _turn_counter=1)
    hermes = Prefetch(adapter)
    assert sent[0]["query"] == hermes._request(prompt, "TEST-session")["query"] == question


def test_snippet_can_match_a_long_query_tail():
    answer = "ORCHARD-6432 marks the matching record."
    text = "Opening of the record. " + "Routine output. " * 80 + answer
    query = "Routine output. " * 600 + "\nWhat is ORCHARD-6432?"
    assert "ORCHARD-6432" in query_focused_snippet(text, query, max_chars=110)


def test_budget_admission_keeps_a_higher_scoring_event_that_fits():
    candidates = [
        CandidateRef("event", "TEST-relevant-long", 1, "lexical", fusion_score=0.01),
        CandidateRef("event", "TEST-less-relevant-short", 1, "lexical", fusion_score=0.02),
    ]
    texts = ["Orchard inspection notes. " * 150, "Orchard ports."]
    pairs = [
        (cand, RetrievedObject(cand.ref, 1, "event", body, "human_direct", "current", "", (), "direct_report", True))
        for cand, body in zip(candidates, texts, strict=True)
    ]
    keys = tuple(cand.key for cand in candidates)
    scores = tuple((candidate_score_key(key), score) for key, score in zip(keys, (0.90, 0.86), strict=True))
    verdict = GatekeeperVerdict("test-rerank", keys, scores=scores)
    ranked = _rerank_pairs(pairs, verdict, frozenset(), scored_keys=set(keys))
    assert event_admission_order(ranked, SearchLimits(max_items=1, budget_tokens=1500))[0][0].key == keys[0]


def test_conversation_window_keeps_order_and_bounds_timestamp_work(tmp_path, monkeypatch):
    core, ctx = _store(tmp_path)
    seed = capture(core, ctx, "First stored turn.")
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        fields = [row[1] for row in conn.execute("PRAGMA table_info(source_events)")]
        row = dict(conn.execute("SELECT * FROM source_events WHERE event_id=?", (seed.ref,)).fetchone())
        start = datetime(2026, 1, 1, tzinfo=UTC)
        rows = [
            {
                **row,
                "event_id": f"TEST-window-{i}",
                "source_event_key": f"TEST-window-{i}",
                "source_id": 10_000 + i,
                "source_group_key": f"TEST-window-{i}",
                "content": f"Turn {i}.",
                "occurred_at": (start + timedelta(seconds=i)).isoformat(),
            }
            for i in range(2000)
        ]
        rows[-5].update(occurred_at=rows[-4]["occurred_at"].replace("+00:00", ".0000000Z"))
        rows[-6].update(occurred_at=rows[-1]["occurred_at"].replace("+00:00", ".100000Z"))
        rows[-3].update(content="<private>Hidden turn.</private>")
        rows[-2].update(content=" ")
        conn.executemany(
            f"INSERT INTO source_events({','.join(fields)}) VALUES ({','.join('?' for _ in fields)})",
            [tuple(item[field] for field in fields) for item in rows],
        )
    normalize = prompt_recall.normalized_turn_time
    calls = []

    def counting_normalize(value):
        calls.append(value)
        return normalize(value)

    monkeypatch.setattr(prompt_recall, "normalized_turn_time", counting_normalize)
    read = core.storage.read
    window_ms = []

    @contextmanager
    def timed_read(*args, **kwargs):
        with read(*args, **kwargs) as tx:
            started = perf_counter()
            yield tx
            window_ms.append((perf_counter() - started) * 1000)

    monkeypatch.setattr(core.storage, "read", timed_read)
    elapsed = []
    for _ in range(21):
        calls.clear()
        started = perf_counter()
        window = prompt_recall._conversation_window(
            core,
            ctx,
            current_refs=("TEST-window-1999@1",),
            current_prompt="Turn 1999.",
            current_occurred_at=rows[-1]["occurred_at"],
            remaining_seconds=0.05,
        )
        elapsed.append((perf_counter() - started) * 1000)
        assert window == (("Turn 1995.", "TEST-window-1995@1"), ("Turn 1996.", "TEST-window-1996@1"))
        assert len(calls) <= 70
    p50 = median(window_ms[1:])
    print(f"2000-turn window median {p50:.3f} ms in snapshot, {median(elapsed[1:]):.3f} ms including snapshot")
    assert p50 < 2.0


def test_notice_confirmation_fetches_targets_in_one_query(tmp_path, monkeypatch):
    core, ctx = _store(tmp_path)
    notice = {"marker": "current", "targets": [("event", f"TEST-target-{i}", 1, "object") for i in range(4)]}
    with core.storage.write(ctx) as tx:
        tx._check(write=True).executemany(
            "INSERT INTO session_brief_injections(entry_id,session_id,object_kind,object_ref,revision,"
            "delivered_at,delivery_compacted_seq) VALUES (?,?,?,?,?,'2026-01-01T00:00:00Z',0)",
            [
                (session_brief.session_entry(ctx), ctx.session_id, kind, ref, rev)
                for kind, ref, rev, _ in notice["targets"]
            ],
        )
    monkeypatch.setattr(session_injection, "_row_notices", lambda *_: [notice])
    monkeypatch.setattr(session_injection, "_matches_notice", lambda *_: True)
    brief = {"_injection": {"notices": [notice]}}
    with core.storage.read(ctx) as tx:
        sql = []
        conn = tx._check()
        conn.set_trace_callback(sql.append)
        try:
            assert session_injection._notices_valid(tx, session_injection._search(core.clock, ctx), brief, {}, True)
        finally:
            conn.set_trace_callback(None)
        assert sum("session_brief_injections" in statement for statement in sql) == 1
