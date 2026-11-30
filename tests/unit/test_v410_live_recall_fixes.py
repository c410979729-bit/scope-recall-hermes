"""Regression checks for bounded recall and gatekeeper diagnostics."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import scope_recall.core.recall as recall_module
from scope_recall.adapters.clients.hook_answer import HookDiagnostics
from scope_recall.adapters.clients.prompt_recall import sync_gatekeeper_diagnostics
from scope_recall.core.duplicate_collapse import DistinctContent
from scope_recall.core.recall import _SelectInput
from scope_recall.core.recall_gatekeeper import GatekeeperVerdict
from scope_recall.core.recall_packet import RecallPacketCompiler
from scope_recall.core.recall_restatement import prioritize_summary_originals
from scope_recall.core.retrieval import CandidateRef, RetrievedObject, SearchContext
from scope_recall.core.vector_failure import using_vector_trace, vector_trace_fields

from tests.contract.test_claims import capture
from tests.unit.test_v410_unified_pipeline import RecordingGatekeeper, _store
from tests.v11_support import recall_request


def test_gatekeeper_leaves_time_for_background_and_both_release_reads(tmp_path, monkeypatch):
    now = 100.0

    def approve(request, budget):
        nonlocal now
        now += budget
        return GatekeeperVerdict("local_onnx", tuple(candidate.key for candidate in request.candidates))

    core, ctx = _store(tmp_path, gatekeeper=RecordingGatekeeper(approve))
    source = capture(core, ctx, "Orchard deployment port is 6432.")
    monkeypatch.setattr(core.clock, "monotonic", lambda: now)

    def delayed(fn, seconds):
        def call(*args, **kwargs):
            nonlocal now
            now += seconds
            return fn(*args, **kwargs)

        return call

    monkeypatch.setattr(recall_module, "visible_evidence", delayed(recall_module.visible_evidence, 0.16))
    pipeline = core.recall_pipeline
    monkeypatch.setattr(pipeline, "_add_background", delayed(pipeline._add_background, 0.10))
    monkeypatch.setattr(RecallPacketCompiler, "_verify", delayed(RecallPacketCompiler._verify, 0.09))
    monkeypatch.setattr(RecallPacketCompiler, "_fence", delayed(RecallPacketCompiler._fence, 0.10))

    packet = core.recall_packet(ctx, recall_request(query="Orchard port", max_items=3), deadline_seconds=1.8)

    assert source.ref in {item["ref"] for item in packet["items"]}, packet["gaps"]
    assert not any(gap.startswith("deadline_exceeded") for gap in packet["gaps"])


def _pair(kind, ref, content, *, evidence=(), metadata=(), revision=1):
    candidate = CandidateRef(kind, ref, revision, "lexical")
    obj = RetrievedObject(
        ref, revision, kind, content, "human_direct", "current", "", evidence, "direct_report", True, metadata=metadata
    )
    return candidate, obj


@pytest.mark.parametrize(("pool_size", "cap"), [(12, 12), (48, 16)])
def test_summary_review_is_bounded_and_retains_the_versioned_original(tmp_path, monkeypatch, pool_size, cap):
    core, ctx = _store(tmp_path)
    working = SearchContext.from_request(
        recall_request(query="Orchard port", mode="current", max_items=3),
        ctx,
        now=core.clock.utc_now(),
        deadline=core.clock.monotonic() + 5,
    )
    working = replace(working, limits=replace(working.limits, candidate_pool=pool_size), packet_selection=True)
    quote = "Orchard deployment port is 6432."
    original = _pair("event", "TEST-original", quote, revision=2)
    summary = _pair(
        "claim",
        "TEST-summary",
        quote,
        evidence=("TEST-original@2",),
        metadata=(
            ("qualification_reason", "grounded_session_summary"),
            ("payload_json", json.dumps({"evidence_spans": [{"quote": quote}]})),
        ),
    )
    filler = [_pair("event", f"TEST-{n}", f"Orchard note {n}.") for n in range(48)]
    older = _pair("event", "TEST-original", "Orchard deployment port was 1432.")
    gated = [summary, *filler[:30], older, original, *filler[30:]]
    overflow = (filler[-1][0],)
    prepared = _SelectInput(gated, DistinctContent(), overflow, frozenset(), None, frozenset())
    pipeline = core.recall_pipeline
    monkeypatch.setattr(pipeline, "_apply_gatekeeper", lambda *_: (gated, frozenset(), False, None))

    selected = pipeline._finish_selection(working, prepared, [], None)

    assert len(selected.ranked) == cap
    assert selected.ranked[:6] == gated[:6]
    assert original in selected.ranked and older not in selected.ranked
    reordered = prioritize_summary_originals(selected.ranked)
    assert [candidate for candidate, _ in reordered[:2]] == [original[0], summary[0]]
    assert selected.overflow == overflow


@pytest.mark.parametrize("decided_empty", [False, True])
def test_gatekeeper_trace_survives_wire_filter_and_updates_hook(tmp_path, decided_empty):
    def decide(request, _budget):
        keys = () if decided_empty else tuple(candidate.key for candidate in request.candidates)
        return GatekeeperVerdict("local_onnx", keys, decided_empty=decided_empty)

    core, ctx = _store(tmp_path, gatekeeper=RecordingGatekeeper(decide))
    capture(core, ctx, "Orchard deployment port is 6432.")
    trace = {}
    with using_vector_trace(trace):
        packet = core.recall_packet(ctx, recall_request(query="Orchard port"))

    wire_trace = vector_trace_fields(json.loads(json.dumps(trace)))
    assert bool(packet["items"]) is not decided_empty
    assert wire_trace["gatekeeper_backend"] == "local_onnx"
    assert wire_trace["gate_decided_empty"] is decided_empty
    diagnostics = HookDiagnostics()
    sync_gatekeeper_diagnostics(diagnostics, {"items": packet["items"]}, wire_trace)
    assert diagnostics.gatekeeper_backend == "local_onnx"
    assert diagnostics.gate_decided_empty is decided_empty


def test_gatekeeper_trace_filters_unrecognized_wire_values():
    assert not vector_trace_fields({"gatekeeper_backend": "custom-provider", "gate_decided_empty": 1})
