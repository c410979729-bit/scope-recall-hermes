"""Regression tests for recall gatekeeper budget, dedup, input hygiene, and reranker fallback fixes."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
from scope_recall.contracts import InstanceBinding, TrustedContext
from scope_recall.core.auto_recall import automatic_recall_route, automatic_recall_skip_reason
from scope_recall.core.capture_filters import strip_attachment_placeholders, unwrap_codex_question_reply
from scope_recall.core.composition import CoreConfig, MemoryCore
from scope_recall.core.injection_format import item_content
from scope_recall.core.recall import _cap_same_evidence_claims, _complementary_relations
from scope_recall.core.recall_gatekeeper import (
    GatekeeperCandidate,
    GatekeeperRequest,
    _focus_event_sentences,
    gatekeeper_text_view,
)
from scope_recall.core.recall_needs import asks_for_history_or_change, asks_for_multiple_items
from scope_recall.core.recall_policy import (
    code_identifiers,
    compact_topic_terms,
    compound_code_identifiers,
    hard_identifiers,
)
from scope_recall.core.retrieval import CandidateRef, RetrievedObject, SearchContext, SearchLimits
from scope_recall.runtime import local_reranker as rerank
from scope_recall.runtime.auxiliary import AuxiliaryRuntimeConfig, build_auxiliary_runtime, build_gatekeeper
from scope_recall.runtime.consolidation_models import ConsolidationRouteConfig
from scope_recall.runtime.model_budget import (
    ModelPricing,
    default_budget_policy,
    initialize_auxiliary_budget_ledger,
)
from scope_recall.runtime.rerank_models import GatekeeperConfig

from tests.v11_support import source_event


def _search_context(query: str, *, mode: str = "auto", tmp_path: Path) -> SearchContext:
    binding = InstanceBinding("TEST-agent", "TEST-install", tmp_path, frozenset({"TEST-scope"}), True)
    trusted = TrustedContext(binding, "TEST-session", frozenset({"TEST-scope"}), "human_direct")
    return SearchContext(
        query,
        mode,
        None,
        (),
        SearchLimits(),
        time.monotonic() + 5.0,
        "2026-12-06T00:00:00+00:00",
        trusted,
    )


def _claim_obj(ref: str, *, source_ref: str, temporal_status: str = "historical", content: str = "") -> RetrievedObject:
    return RetrievedObject(
        ref=ref,
        revision=1,
        kind="claim",
        content=content or json.dumps({"subject": "s", "predicate": "p", "value_text": ref}),
        origin="human_direct",
        temporal_status=temporal_status,
        applicability="project:TEST",
        evidence_refs=(source_ref,),
        basis="extracted_claim",
        expandable=True,
    )


def test_attachment_placeholders_and_generic_screenshot_names_are_not_code_anchors():
    prompt = "@image#1:Clipboard_Screenshot.png 翻译一下"
    assert strip_attachment_placeholders(prompt) == "翻译一下"
    assert code_identifiers(prompt) == frozenset()
    assert compound_code_identifiers(prompt) == frozenset()
    assert hard_identifiers(prompt) == frozenset()
    assert compact_topic_terms(prompt) == ()
    assert automatic_recall_skip_reason(prompt) == "unanchored_followup"
    assert automatic_recall_skip_reason("@image#1:Clipboard_Screenshot.png") == "unanchored_followup"
    assert code_identifiers("查 UserPromptSubmit 和 settings_panel.py") == frozenset(
        {"userpromptsubmit", "settings_panel.py"}
    )
    assert code_identifiers("@file#1:settings_panel.py 之前为什么报过错") == frozenset({"settings_panel.py"})


def test_unanchored_status_and_action_prompts_do_not_promote_compact_topics():
    for prompt in ("下载完了吗？", "改好！", "启动服务", "重启服务", "翻译一下"):
        assert compact_topic_terms(prompt) == (), prompt
    # Pure local transform skips immediately without needing session history.
    assert automatic_recall_skip_reason("翻译一下") == "unanchored_followup"
    assert automatic_recall_skip_reason("总结一下") == "unanchored_followup"
    # Nouns and named targets remain searchable.
    assert compact_topic_terms("请问我有多少服务器") == ("务器", "服务")
    assert automatic_recall_skip_reason("翻译一下 README.md") is None
    assert automatic_recall_skip_reason("启动 Redis 服务") is None


def test_unanchored_status_and_action_prompts_skip_in_active_session(tmp_path):
    store_dir = tmp_path / "store"
    store_dir.mkdir()
    binding = InstanceBinding("TEST-agent", "TEST-install", store_dir, frozenset({"TEST-scope"}), True)
    core = MemoryCore(CoreConfig(binding))
    core.storage.initialize()
    ctx = TrustedContext(binding, "TEST-session", frozenset({"TEST-scope"}), "human_direct")
    event = source_event(
        content="开始部署 Orchard 服务",
        source_event_key="turn-1",
        occurred_at="2026-12-06T00:00:00+00:00",
    )
    assert core.record_event(ctx, event, scope_id="TEST-scope", remaining_seconds=5).durability == "persisted"
    with core.storage.read(ctx) as tx:
        assert automatic_recall_route("下载完了吗？", tx=tx, context=ctx) == "session_status"
        assert automatic_recall_route("改好！", tx=tx, context=ctx) == "unanchored_followup"
        assert automatic_recall_route("启动服务", tx=tx, context=ctx) == "unanchored_followup"


def test_codex_question_reply_envelope_unwraps_for_gatekeeper_and_injection():
    envelope = (
        "<send_user_message_question_reply>\n"
        + json.dumps(
            [
                {
                    "questionItemId": '["request_user_input_async","call_abc123XYZ",0]',
                    "question": "是否保留本地服务？",
                    "answer": "保留并切换测试包",
                }
            ],
            ensure_ascii=False,
        )
        + "\n</send_user_message_question_reply>"
    )
    unwrapped = unwrap_codex_question_reply(envelope)
    assert unwrapped == "Q: 是否保留本地服务？ | A: 保留并切换测试包"
    assert "call_abc123XYZ" not in unwrapped
    assert item_content({"kind": "event", "content": envelope}) == unwrapped
    obj = RetrievedObject(
        ref="event-1",
        revision=1,
        kind="event",
        content=envelope,
        origin="human_direct",
        temporal_status="current",
        applicability="",
        evidence_refs=("event-1@1",),
        basis="direct_report",
        expandable=True,
    )
    view = gatekeeper_text_view(obj, query="本地服务")
    assert "send_user_message_question_reply" not in view
    assert "call_abc123XYZ" not in view
    assert "保留并切换测试包" in view
    assert code_identifiers(envelope) == frozenset()


def test_measurement_tokens_excluded_from_hard_identifiers():
    assert hard_identifiers("timeout is 500ms or 10min with 2gb ram on 1st try") == frozenset()
    assert hard_identifiers("H100 gpt4o v4.2.1") == frozenset({"h100", "gpt4o", "v4.2.1"})


def test_focus_event_sentences_preserves_duplicate_sentences():
    text = (
        "Welcome to the workspace overview. "
        "Orchard runs on port 8080 cleanly. "
        "Orchard runs on port 8080 cleanly. "
        "Please verify after restart."
    )
    focused = _focus_event_sentences(text, "Orchard port 8080", ("orchard", "port"))
    assert focused.count("Orchard runs on port 8080 cleanly.") == 2


def test_same_evidence_root_claims_are_capped_in_automatic_injection(tmp_path):
    ctx = _search_context("部署流程是什么", tmp_path=tmp_path)
    pairs = [
        (
            CandidateRef("claim", f"claim-{i}", 1, "claim_lexical", fusion_score=0.9 - i * 0.01),
            _claim_obj(f"claim-{i}", source_ref="event-shared@1", temporal_status="historical"),
        )
        for i in range(5)
    ]
    distinct = (
        CandidateRef("claim", "claim-other", 1, "claim_lexical", fusion_score=0.5),
        _claim_obj("claim-other", source_ref="event-other@1", temporal_status="historical"),
    )
    capped = _cap_same_evidence_claims([*pairs, distinct], ctx, "部署流程是什么")
    assert [cand.ref for cand, _ in capped] == ["claim-0", "claim-other"]

    # When the source event itself is already kept, unpromoted historical claims from it fold completely.
    event_pair = (
        CandidateRef("event", "event-shared", 1, "lexical", fusion_score=0.95),
        RetrievedObject(
            ref="event-shared",
            revision=1,
            kind="event",
            content="部署流程详情",
            origin="human_direct",
            temporal_status="current",
            applicability="project:TEST",
            evidence_refs=("event-shared@1",),
            basis="direct_report",
            expandable=True,
        ),
    )
    capped_with_event = _cap_same_evidence_claims([event_pair, *pairs, distinct], ctx, "部署流程是什么")
    assert [cand.ref for cand, _ in capped_with_event] == ["event-shared", "claim-other"]


def test_complementary_relations_respect_onnx_min_score():
    seed = (
        CandidateRef("event", "ev-1", 1, "lexical", fusion_score=0.9),
        RetrievedObject(
            ref="ev-1",
            revision=1,
            kind="event",
            content="Orchard uses Redis.",
            origin="human_direct",
            temporal_status="current",
            applicability="",
            evidence_refs=("ev-1@1",),
            basis="direct_report",
            expandable=True,
        ),
    )
    low_rel = (
        CandidateRef("event", "ev-2", 1, "relation", fusion_score=0.4),
        RetrievedObject(
            ref="ev-2",
            revision=1,
            kind="event",
            content="Redis port note.",
            origin="human_direct",
            temporal_status="current",
            applicability="",
            evidence_refs=("ev-2@1",),
            basis="direct_report",
            expandable=True,
        ),
    )
    parents = {low_rel[0].key: seed[0].key}
    scores = {f"event:{seed[0].ref}@{seed[0].revision}": 0.92, f"event:{low_rel[0].ref}@{low_rel[0].revision}": 0.01}
    assert (
        _complementary_relations(
            [seed, low_rel],
            parents,
            {seed[0].key},
            frozenset(),
            "Orchard Redis port",
            scores=scores,
            min_score=0.25,
        )
        == set()
    )


def test_history_queries_do_not_trigger_multi_item_counting_aggregation():
    assert asks_for_history_or_change("以前用的是什么模型")
    assert not asks_for_history_or_change("之前的报错怎么看")
    assert not asks_for_multiple_items("以前用的是什么模型")
    assert asks_for_multiple_items("有哪些服务器")


def test_provisioned_local_onnx_does_not_silently_fallback_to_paid_consolidation_llm(tmp_path, monkeypatch):
    endpoints = tmp_path / "endpoints"
    endpoints.mkdir()
    model_dir = tmp_path / "models" / "hs-rerank-1"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "tokenizer.json").write_bytes(b"{}")
    (model_dir / "onnx" / "model.onnx").write_bytes(b"onnx")
    monkeypatch.setattr(rerank, "library_endpoints_dir", lambda _: endpoints)
    monkeypatch.setattr(rerank, "resolve_shared_model_dir", lambda _=None: model_dir)

    scorer = rerank.make_runtime_local_scorer(tmp_path, allow_in_process=False)
    assert scorer is not None and scorer.has_local_assets() is True

    calls = []

    class _PaidTransport:
        def post(self, url, *, body, headers, timeout_seconds, max_response_bytes):
            calls.append(url)
            return 200, b'{"choices":[{"message":{"content":"{\\"keep\\":[0]}"}}]}'

    route = ConsolidationRouteConfig(
        "MiniMax-M3",
        "https://example.test/v1/chat/completions",
        "TEST_CONSOLIDATION_KEY",
        "max_tokens",
        65_536,
    )
    policy = replace(
        default_budget_policy(),
        cap_micro_usd=50_000,
        total_call_cap=8,
        total_input_cap=10_000,
        total_output_cap=100,
        model_reserve_output={route.model: 65_536},
        pricing={route.model: ModelPricing("1", "1")},
        approved_models=frozenset({route.model}),
    )
    ledger = tmp_path / "budget.sqlite3"
    initialize_auxiliary_budget_ledger(ledger, policy)
    auxiliary = build_auxiliary_runtime(
        AuxiliaryRuntimeConfig(False, True, None, ledger, policy, None, route, 32_768),
        transport=_PaidTransport(),
        credential_getter=lambda _: "synthetic",
    )
    try:
        gate = build_gatekeeper(GatekeeperConfig(mode="auto"), auxiliary=auxiliary, local_scorer=scorer)
        cand = GatekeeperCandidate(0, ("claim", "c1", 1), "claim", "human_direct", "current", "", "doc", True)
        verdict = gate.evaluate(GatekeeperRequest("q", (), (cand,)), remaining_seconds=2.0)
        assert verdict.backend == "clue_fallback"
        assert verdict.fallback_reason == "local_reranker_endpoint_unavailable"
        assert calls == []
    finally:
        auxiliary.close()


def test_make_runtime_local_scorer_survives_startup_before_model_download(tmp_path, monkeypatch):
    endpoints = tmp_path / "endpoints"
    endpoints.mkdir()
    model_dir = tmp_path / "models" / "hs-rerank-1"
    monkeypatch.setattr(rerank, "library_endpoints_dir", lambda _: endpoints)
    monkeypatch.setattr(rerank, "resolve_shared_model_dir", lambda _=None: model_dir)
    monkeypatch.setattr(rerank, "find_spec", lambda _: object())

    scorer = rerank.make_runtime_local_scorer(tmp_path, allow_in_process=True)
    assert scorer is not None
    assert scorer.is_available() is False
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "tokenizer.json").write_bytes(b"{}")
    (model_dir / "onnx" / "model.onnx").write_bytes(b"onnx")
    assert scorer.is_available() is True


def test_auto_recall_skips_bare_chinese_context_actions_without_skipping_anchored_targets():
    from scope_recall.core.auto_recall import _conversation_reason, automatic_recall_route

    for prompt in (
        "清掉吧",
        "清理一下",
        "清一下",
        "删掉吧",
        "全部删掉",
        "修吧",
        "修一下",
        "修复一下",
        "改吧",
        "改一下",
    ):
        assert _conversation_reason(prompt) == "context_action", f"expected context_action for {prompt!r}"
    for single in ("修", "改", "清", "删"):
        assert _conversation_reason(single) is None
        assert automatic_recall_route(single) == "no_indexed_topic"

    for prompt in ("修一下 auth.py", r"清掉 F:\tmp", "删掉 memory.sqlite3", "升级 ScopeRecall", "修改配色方案"):
        assert _conversation_reason(prompt) is None, f"must not classify anchored prompt {prompt!r}"
        assert automatic_recall_route(prompt) is None, f"must not skip anchored prompt {prompt!r}"


def test_resident_answer_preempts_fallback_before_recall_packet():
    import threading
    from types import SimpleNamespace

    from scope_recall.adapters.clients.hook_answer import HookDiagnostics
    from scope_recall.adapters.clients.prompt_recall import PromptRecall

    release_resident = threading.Event()
    fallback_entered = threading.Event()
    recall_packet_calls: list[dict] = []

    resident_payload = (
        {"hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": "warm-context"}},
        {
            "last_reason": None,
            "recall_vectors": True,
            "gatekeeper_backend": "local_onnx",
            "gate_decided_empty": False,
        },
    )

    def resident(*_args):
        release_resident.wait(timeout=2.0)
        return resident_payload

    class FakeCore:
        def entry_state(self, _ctx):
            return ("active", 1)

        def private_mode(self, _ctx):
            return None

        def recall_packet(self, _ctx, request, **_opts):
            recall_packet_calls.append(request)
            return {"items": [], "gaps": []}

        def prepare_recall_render(self, _ctx, _packet):
            return SimpleNamespace(canonical_text="", context=None)

    class FakeClock:
        def __init__(self):
            self.now = 0.0

        def monotonic(self):
            return self.now

    clock = FakeClock()
    hook = SimpleNamespace(
        host="antigravity",
        core=FakeCore(),
        clock=clock,
        config=SimpleNamespace(entry_id="test-entry", entry_name="test"),
        diagnostics=HookDiagnostics(),
        remote_paths=False,
        call=SimpleNamespace(local_record=True),
        session_of=lambda _p: "sess-1",
        remaining=lambda d: max(0.0, d - clock.monotonic()),
        note=lambda reason, gaps=(): setattr(hook.diagnostics, "last_reason", reason),
        ensure_runtime=lambda *_a, **_kw: None,
        _deferred_attach_audience="aud",
        resident_recall=resident,
        resident_outcome=None,
    )
    prompt = PromptRecall(hook)

    orig_host_entries = prompt._host_entries

    def host_entries_during_race(ctx, sid, rem):
        fallback_entered.set()
        release_resident.set()
        # Give the resident thread a brief slice to complete before fallback reaches recall_packet.
        for _ in range(100):
            if prompt._fallback_cancelled():
                break
            threading.Event().wait(0.005)
        return orig_host_entries(ctx, sid, rem)

    prompt._host_entries = host_entries_during_race
    # Short deadline so initial wait yields promptly and enters fallback while resident is in flight.
    result = prompt.answer({}, SimpleNamespace(compaction_seq=None), "查询上次配置变更", "req-1", (), 1.05, ())
    assert fallback_entered.is_set()
    assert recall_packet_calls == [], "fallback must abort before running a duplicate recall_packet"
    assert result == resident_payload[0]
    assert hook.diagnostics.gatekeeper_backend == "local_onnx"
    assert hook.diagnostics.recall_vectors is True


@pytest.mark.parametrize(
    "resident_answer",
    [
        None,
        ({}, {"last_reason": "deadline_exceeded", "recall_vectors": False}),
        ({}, {"last_reason": None, "recall_vectors": False, "recall_vector_gap": "vector_unavailable"}),
    ],
)
def test_unusable_resident_answer_does_not_preempt_local_fallback(resident_answer):
    import threading
    from types import SimpleNamespace

    from scope_recall.adapters.clients.hook_answer import HookDiagnostics
    from scope_recall.adapters.clients.prompt_recall import PromptRecall

    release_resident = threading.Event()
    recall_packet_calls: list[dict] = []

    def resident(*_args):
        release_resident.wait(timeout=2.0)
        return resident_answer

    class FakeCore:
        def entry_state(self, _ctx):
            return ("active", 1)

        def private_mode(self, _ctx):
            return None

        def recall_packet(self, _ctx, request, **_opts):
            recall_packet_calls.append(request)
            return {"items": [{"kind": "fact", "ref": "c1", "revision": 1}], "gaps": []}

        def prepare_recall_render(self, _ctx, _packet):
            return SimpleNamespace(
                canonical_text=json.dumps({"items": [{"kind": "fact", "ref": "c1", "revision": 1}]}),
                context=None,
            )

    clock = SimpleNamespace(monotonic=lambda: 0.0)
    hook = SimpleNamespace(
        host="antigravity",
        core=FakeCore(),
        clock=clock,
        config=SimpleNamespace(entry_id="test-entry", entry_name="test"),
        diagnostics=HookDiagnostics(),
        remote_paths=False,
        call=SimpleNamespace(local_record=True),
        session_of=lambda _p: "sess-1",
        remaining=lambda d: max(0.0, d - clock.monotonic()),
        note=lambda reason, gaps=(): setattr(hook.diagnostics, "last_reason", reason),
        ensure_runtime=lambda *_a, **_kw: None,
        _deferred_attach_audience="aud",
        resident_recall=resident,
        resident_outcome=None,
    )
    prompt = PromptRecall(hook)
    orig_host_entries = prompt._host_entries

    def host_entries_wait(ctx, sid, rem):
        release_resident.set()
        threading.Event().wait(0.02)
        return orig_host_entries(ctx, sid, rem)

    prompt._host_entries = host_entries_wait
    result = prompt.answer({}, SimpleNamespace(compaction_seq=None), "查询配置", "req-2", (), 1.05, ())
    assert len(recall_packet_calls) == 1, f"unusable resident answer {resident_answer!r} must not cancel fallback"
    assert result.get("hookSpecificOutput", {}).get("additionalContext")


def test_group_members_avoids_scope_time_scan_and_search_honors_budget(tmp_path, monkeypatch):
    from scope_recall.contracts import InstanceBinding, TrustedContext
    from scope_recall.core import CoreConfig, MemoryCore
    from scope_recall.core import session_injection as si
    from scope_recall.core.summary_validity import group_members

    binding = InstanceBinding(
        installation_id="inst-sv",
        agent_id="TEST-agent",
        data_directory=tmp_path / "store",
        scope_ids=frozenset({"scope:test:sv"}),
        installation_kind="local",
        test_mode=True,
    )
    binding.data_directory.mkdir()
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = TrustedContext(binding, "sess-sv", binding.scope_ids, "human_direct")
    ev = {
        "protocol_version": "1.1",
        "source_event_key": "sv-1",
        "source_revision": 1,
        "origin": "human_direct",
        "role": "user",
        "content": "hello summary validity",
        "occurred_at": "2026-09-01T10:00:00Z",
        "recorded_at": "2026-09-01T10:00:00Z",
        "time_precision": "instant",
        "capture_state": "complete",
        "evidence_refs": [],
    }
    rec = core.record_event(ctx, ev, scope_id="scope:test:sv", remaining_seconds=5)
    ep_ref = core.episodes(ctx)[0].ref

    with core.storage.read(ctx) as tx:
        conn = tx._check()
        sess_group = {
            "kind": "session",
            "subject_ref": "sess-sv",
            "entry_id": "local",
            "scope_id": "scope:test:sv",
            "project_id": None,
            "branch_id": None,
        }
        task_group = {**sess_group, "kind": "task", "subject_ref": ep_ref}

        traced: list[str] = []
        conn.set_trace_callback(traced.append)
        try:
            assert [m["ref"] for m in group_members(tx, sess_group)] == [rec.event_refs[0].ref]
            sess_sql = traced[-1]
            assert [m["ref"] for m in group_members(tx, task_group)] == [rec.event_refs[0].ref]
            task_sql = traced[-1]
        finally:
            conn.set_trace_callback(None)

        # Explain the EXACT traced SQL emitted by group_members so any regression fails immediately.
        sess_plan = [row["detail"] for row in conn.execute("EXPLAIN QUERY PLAN " + sess_sql).fetchall()]
        assert all("source_scope_time" not in line for line in sess_plan), sess_plan

        task_plan = [row["detail"] for row in conn.execute("EXPLAIN QUERY PLAN " + task_sql).fetchall()]
        assert any("episode_sequence" in line for line in task_plan), task_plan
        assert all("source_scope_time" not in line for line in task_plan), task_plan

    # Verify prepare() deducts elapsed time before building SearchContext.
    ticks = iter([100.0, 100.25, 100.25, 100.25, 100.25])
    last_tick = [100.0]

    class AdvancingClock:
        def monotonic(self):
            last_tick[0] = next(ticks, last_tick[0])
            return last_tick[0]

        def utc_now(self):
            return "2026-09-01T10:00:00Z"

    seen_budgets: list[float | None] = []
    real_search = si._search

    def spy_search(clock, context, *, remaining_seconds=5.0):
        seen_budgets.append(remaining_seconds)
        return real_search(clock, context, remaining_seconds=remaining_seconds)

    monkeypatch.setattr(si, "_search", spy_search)
    core_clock = MemoryCore(CoreConfig(binding), clock=AdvancingClock())
    core_clock.prepare_session_injection(ctx, "", remaining_seconds=1.0)
    assert seen_budgets and seen_budgets[0] == pytest.approx(0.75)


def test_schema_validator_cache_and_evolve_isolation():
    from scope_recall.contracts import _schema_validator, partition_consolidation_items

    first = _schema_validator("consolidation_result")
    second = _schema_validator("consolidation_result")
    assert first is second
    envelope = {
        "protocol_version": "1.1",
        "source_refs": ["event-1@1"],
        "claim_proposals": [],
        "resume_proposals": [],
        "reference_proposals": [],
    }
    assert partition_consolidation_items(envelope) == {}
    props = first.schema["properties"]
    assert isinstance(props["claim_proposals"]["items"], dict)
    assert isinstance(props["resume_proposals"]["items"], dict)


def test_secret_structure_pattern_names_dedup_and_short_cache():
    from scope_recall.core.secret_patterns import scan_secret_like_text, secret_structure_pattern_names

    long_benign = "neutral_segment " * 25
    assert len(long_benign) > 256
    secret_val = "sk-1234567890abcdef1234567890abcdef"
    payload = {
        "kind": "event",
        "temporal_status": "current",
        "nested": [
            {"kind": "event", "temporal_status": "current", "text": long_benign},
            {"kind": "event", "token": secret_val},
        ],
    }
    names = secret_structure_pattern_names(payload)
    expected = tuple(sorted({m.name for m in scan_secret_like_text(f"token: {json.dumps(secret_val)}")}))
    assert set(expected) <= set(names)
    assert secret_structure_pattern_names({"kind": "event", "items": [{"kind": "event", "text": long_benign}]}) == ()


def _accept_claim(core: MemoryCore, ctx: TrustedContext, scope_id: str, claim: dict):
    refs = list(dict.fromkeys(f"{s['source_ref']}@{s['source_revision']}" for s in claim["evidence_spans"]))
    return core.records.accept_claim_proposals(
        ctx,
        {
            "protocol_version": "1.1",
            "source_refs": refs,
            "claim_proposals": [claim],
            "resume_proposals": [],
            "reference_proposals": [],
        },
        scope_id=scope_id,
        remaining_seconds=10,
    ).items[0]


def test_dirty_scopes_batch_matches_single_scope_manifest(tmp_path):
    from scope_recall.core.session_brief import _scope_manifest, dirty_scopes, rebuild_scope

    scopes = frozenset({"scope:a", "scope:b", "scope:c", "scope:d"})
    binding = InstanceBinding("TEST-agent", "TEST-brief", tmp_path / "store", scopes, True, "shared")
    binding.data_directory.mkdir()
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = TrustedContext(binding, "sess-brief", scopes, "human_direct", entry_id="entry-brief")
    now = "2026-12-06T12:00:00Z"

    with core.storage.write(ctx) as tx:
        tx.registry.register_scopes(scopes)
        tx.registry.register_entry("entry-brief", "Brief Entry", "codex", now=now)
    ev_c = source_event(
        source_event_key="brief-c",
        content="Task context for scope:c.",
        occurred_at="2026-12-06T08:00:00Z",
        recorded_at="2026-12-06T08:00:00Z",
    )
    core.record_event(ctx, ev_c, scope_id="scope:c", remaining_seconds=5)
    ep_c = core.episodes(ctx)[0]
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        conn.execute(
            "INSERT INTO handoffs(handoff_id,task_ref,task_revision,scope_id,project_id,branch_id,project_key,"
            "sender_entry,session_label,confirmed,state,revision,resume_json,safety_state,rules_json,created_at,"
            "expires_at,accepted_entry,draft_key,sender_session,sender_project_root,sender_project_identity) "
            "VALUES('ho-1',?,?,'scope:c',NULL,NULL,NULL,'local','s1',1,'pending',1,'{}','released','[]',"
            "'2026-12-06T09:00:00Z','2026-12-06T11:00:00Z',NULL,NULL,'s1',NULL,'local')",
            (ep_c.ref, ep_c.revision),
        )
    for idx, scope_id in enumerate(("scope:a", "scope:b")):
        ev = source_event(
            source_event_key=f"brief-{idx}",
            content=f"Preference for {scope_id}: concise-{idx} replies.",
            occurred_at="2026-12-06T10:00:00Z",
            recorded_at="2026-12-06T10:00:00Z",
        )
        rec = core.record_event(ctx, ev, scope_id=scope_id, remaining_seconds=5)
        _accept_claim(
            core,
            ctx,
            scope_id,
            {
                "kind": "preference",
                "subject": "user",
                "predicate": "reply_style",
                "value_text": f"concise-{idx}",
                "conditions": [],
                "statement_kind": "assertion",
                "valid_from": "2026-12-06T10:00:00Z",
                "valid_to": None,
                "evidence_spans": [{"source_ref": rec.event_refs[0].ref, "source_revision": 1, "quote": ev["content"]}],
            },
        )
    with core.storage.write(ctx) as tx:
        rebuild_scope(tx, "scope:a", now)

    ordered = ("scope:a", "scope:b", "scope:c", "scope:d")
    with core.storage.read(ctx) as tx:
        conn = tx._check()
        existing = dict(conn.execute("SELECT scope_id,signature FROM session_briefs").fetchall())
        expected = tuple(s for s in ordered if s == "scope:c" or existing.get(s) != _scope_manifest(conn, s, now)[0])
        assert dirty_scopes(tx, ordered, now) == expected
        assert expected == ("scope:b", "scope:c", "scope:d")
    with core.storage.write(ctx) as tx:
        rebuild_scope(tx, "scope:b", now)
        rebuild_scope(tx, "scope:d", now)
    with core.storage.read(ctx) as tx:
        assert dirty_scopes(tx, ordered, now) == ("scope:c",)


def test_expire_tool_vectors_keeps_fresh_copy_against_expired_unembedded_or_blocked_older_copies(tmp_path):
    from scope_recall.runtime.vector_retention import expire_tool_vectors

    scope = "scope:ret"
    binding = InstanceBinding("TEST-agent", "TEST-ret", tmp_path / "store", frozenset({scope}), True)
    binding.data_directory.mkdir()
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = TrustedContext(binding, "sess-ret", frozenset({scope}), "tool_observation")

    def add_tool(key: str, content: str, persisted_at: str, *, embedded: bool, blocked: bool = False) -> str:
        ev = source_event(
            source_event_key=key,
            origin="tool_observation",
            role="tool",
            content=content,
            occurred_at=persisted_at,
            recorded_at=persisted_at,
        )
        ref = core.record_event(ctx, ev, scope_id=scope, remaining_seconds=5).event_refs[0].ref
        with core.storage.write(ctx) as tx:
            conn = tx._check(write=True)
            conn.execute("UPDATE source_events SET persisted_at=? WHERE event_id=?", (persisted_at, ref))
            state = "done" if embedded else "pending"
            updated = conn.execute(
                "UPDATE work_items SET state=? WHERE work_type='embed' AND subject_ref=?",
                (state, ref),
            ).rowcount
            if updated == 0 and embedded:
                conn.execute(
                    "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
                    "VALUES('embed',?,1,?,'done',?)",
                    (ref, scope, persisted_at),
                )
            if blocked:
                op_id = f"del-{key}"
                conn.execute(
                    "INSERT INTO deletion_operations(operation_id,request_sha256,mode,scope_ids_json,"
                    "requested_refs_json,expected_revisions_json,created_at,memory_epoch,layers_json,"
                    "active_content_removed) VALUES(?,?,'suppress',?,?,?,?,1,'[]',0)",
                    (op_id, f"sha-{key}", json.dumps([scope]), json.dumps([ref]), "{}", persisted_at),
                )
                conn.execute(
                    "INSERT INTO object_blocks(object_kind,object_ref,scope_id,read_blocked,suppressed,operation_id) "
                    "VALUES('event',?,?,0,1,?)",
                    (ref, scope, op_id),
                )
        return ref

    e1_old = add_tool("t1", "identical build log alpha", "2026-11-01T10:00:00Z", embedded=True)
    e2_fresh = add_tool("t2", "identical build log alpha", "2026-12-05T10:00:00Z", embedded=True)
    e3_unemb = add_tool("t3", "identical build log beta", "2026-12-04T10:00:00Z", embedded=False)
    e4_fresh = add_tool("t4", "identical build log beta", "2026-12-05T10:00:00Z", embedded=True)
    e5_block = add_tool("t5", "identical build log gamma", "2026-12-04T10:00:00Z", embedded=True, blocked=True)
    e6_fresh = add_tool("t6", "identical build log gamma", "2026-12-05T10:00:00Z", embedded=True)
    e7_live = add_tool("t7", "identical build log delta", "2026-12-04T10:00:00Z", embedded=True)
    e8_dup = add_tool("t8", "identical build log delta", "2026-12-05T10:00:00Z", embedded=True)

    deleted: list[str] = []
    counts = expire_tool_vectors(
        core.storage,
        ctx,
        deleted.extend,
        embedding_space="test-space",
        cutoff="2026-11-22T00:00:00Z",
        limit=50,
        remaining_seconds=5.0,
    )
    assert dict(counts) == {"repeat": 1, "window": 1}
    with core.storage.read(ctx) as tx:
        reasons = dict(tx._check().execute("SELECT source_ref,reason FROM expired_vectors").fetchall())
    assert reasons == {e1_old: "window", e8_dup: "repeat"}
    for survivor in (e2_fresh, e3_unemb, e4_fresh, e5_block, e6_fresh, e7_live):
        assert survivor not in reasons


def test_full_private_interval_blocks_toctou_recall_and_read_surfaces_with_owner_exemption(tmp_path):
    from scope_recall.contracts import ContractError
    from scope_recall.core import private
    from scope_recall.core.restore import InstallationMaintenance
    from scope_recall.core.retrieval import CollectionQuery
    from scope_recall.core.retrieval_storage import scope_digest

    scope = "scope:priv"
    binding = InstanceBinding("TEST-agent", "TEST-priv", tmp_path / "store", frozenset({scope}), True)
    binding.data_directory.mkdir()

    class FixedClock:
        def __init__(self, now: str) -> None:
            self._now = now
            self._mono = 100.0

        def utc_now(self) -> str:
            return self._now

        def monotonic(self) -> float:
            self._mono += 0.001
            return self._mono

    clock = FixedClock("2026-12-06T10:00:00Z")
    core = MemoryCore(CoreConfig(binding), clock=clock)
    core.initialize()
    ctx_priv = TrustedContext(binding, "sess-priv", frozenset({scope}), "human_direct")
    ctx_pub = TrustedContext(binding, "sess-pub", frozenset({scope}), "human_direct")

    ev = source_event(
        source_event_key="priv-1",
        content="My secret codename for zephyr_vault is cobalt-orchid.",
        occurred_at="2026-12-06T09:00:00Z",
        recorded_at="2026-12-06T09:00:00Z",
    )
    ev_ref = core.record_event(ctx_priv, ev, scope_id=scope, remaining_seconds=5).event_refs[0].ref
    claim = _accept_claim(
        core,
        ctx_priv,
        scope,
        {
            "kind": "decision",
            "subject": "zephyr_vault",
            "predicate": "codename",
            "value_text": "cobalt-orchid",
            "conditions": [],
            "statement_kind": "decision",
            "valid_from": "2026-12-06T09:00:00Z",
            "valid_to": None,
            "evidence_spans": [{"source_ref": ev_ref, "source_revision": 1, "quote": ev["content"]}],
        },
    )
    assert claim.state == "active"
    with core.storage.write(ctx_priv) as tx:
        tx.sources.index_source(ev_ref, 1)

    # 1. TOCTOU race: open full private interval on sess-priv right after search() returns.
    real_search = core.recall_pipeline.search
    opened = {"done": False}

    def racing_search(search_context):
        result = real_search(search_context)
        if not opened["done"]:
            opened["done"] = True
            private.open_interval(core.storage, clock, ctx_pub, target="session", session="sess-priv", mode="full")
        return result

    core.recall_pipeline.search = racing_search
    packet = core.recall_packet(
        ctx_pub,
        {
            "protocol_version": "1.1",
            "request_id": "req-toctou",
            "query": "zephyr_vault codename cobalt-orchid",
            "mode": "current",
            "max_items": 6,
            "budget_tokens": 2048,
        },
        background_without_evidence=False,
    )
    assert packet["items"] == []
    core.recall_pipeline.search = real_search

    # 2. Steady-state non-recall read surfaces must also block cross-session private data.
    profile = core.profile(ctx_pub, {"protocol_version": "1.1", "request_id": "req-prof", "subject": "zephyr_vault"})
    assert profile["sections"]["decisions"] == []
    entity = core.entity(
        ctx_pub,
        {"protocol_version": "1.1", "request_id": "req-ent", "action": "related", "subject": "zephyr_vault"},
    )
    assert entity["statements"] == []
    epoch = core.memory_epoch(ctx_pub)
    digest = scope_digest(ctx_pub)
    assert (
        core.collection(
            ctx_pub, CollectionQuery("event", page_size=10, memory_epoch=epoch, scope_digest=digest, mode="history")
        ).items
        == ()
    )
    assert (
        core.collection(
            ctx_pub, CollectionQuery("claim", page_size=10, memory_epoch=epoch, scope_digest=digest, mode="history")
        ).items
        == ()
    )
    with pytest.raises(ContractError) as ev_exc:
        core.inspect_object(ctx_pub, ev_ref)
    assert ev_exc.value.code == "SOURCE_MISSING"
    with pytest.raises(ContractError) as cl_exc:
        core.inspect_object(ctx_pub, claim.ref)
    assert cl_exc.value.code == "SOURCE_MISSING"
    assert core.search_sources(ctx_pub, "cobalt-orchid") == ()
    assert core.source(ctx_pub, ev_ref, 1) is None
    assert core.current_claim(ctx_pub, claim.ref) is None

    # 3. Local owner authority inspection remains exempt during private mode.
    owner = InstallationMaintenance(ctx_pub)
    assert core.inspect_object(ctx_pub, ev_ref, owner_authority=owner).value is not None
    assert core.inspect_object(ctx_pub, claim.ref, owner_authority=owner).value is not None


def test_truth_connection_unc_uri_and_long_path_guards(tmp_path, monkeypatch):
    import os
    import sqlite3

    from scope_recall.core import truth_connection as tc

    if os.name == "nt":
        unc_uri = tc._sqlite_uri(Path(r"\\127.0.0.1\c$\scope\memory.sqlite3"), "mode=ro")
        assert unc_uri == "file:////127.0.0.1/c%24/scope/memory.sqlite3?mode=ro"

    assert tc._uri_open_fallback_allowed(sqlite3.OperationalError("unable to open database file"))
    assert tc._uri_open_fallback_allowed(sqlite3.OperationalError("invalid uri authority: host"))
    assert not tc._uri_open_fallback_allowed(sqlite3.OperationalError("database is locked"))

    # Missing file with mode="rw" must raise and never create an empty file, even on a >=240-char path.
    deep = tmp_path
    while len(str(deep / "memory.sqlite3")) < 250:
        deep = deep / ("d" * 40)
    missing = deep / "memory.sqlite3"
    with pytest.raises((sqlite3.OperationalError, tc.TruthDatabaseConnectionError)):
        tc.connect_truth_database(missing, mode="rw")
    assert not tc._io_path(missing).exists()

    # Read-only query_only=False must never downgrade to uri=False plain handle on URI open error.
    existing = tmp_path / "ro_guard.sqlite3"
    with sqlite3.connect(existing) as seed:
        seed.execute("CREATE TABLE t(x INT)")
    monkeypatch.setattr(tc, "_windows_long_path", lambda _path: True)
    real_connect = sqlite3.connect

    def fail_uri(target, *args, **kwargs):
        if kwargs.get("uri"):
            raise sqlite3.OperationalError("unable to open database file")
        return real_connect(target, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", fail_uri)
    with pytest.raises(sqlite3.OperationalError):
        tc.connect_readonly_sqlite(existing, query_only=False)
    conn = tc.connect_readonly_sqlite(existing, query_only=True)
    try:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
    finally:
        conn.close()


def test_worker_skip_projections_avoids_starving_fresh_lexical_work(tmp_path):
    from scope_recall.core.worker import WorkerConfig, drain_worker

    scope = "scope:wk"
    binding = InstanceBinding("TEST-agent", "TEST-wk", tmp_path / "store", frozenset({scope}), True)
    binding.data_directory.mkdir()

    class FixedClock:
        def __init__(self) -> None:
            self._mono = 10.0

        def utc_now(self) -> str:
            return "2026-12-06T12:00:00Z"

        def monotonic(self) -> float:
            self._mono += 0.001
            return self._mono

    class RateLimitedJudgeModel:
        def propose(self, *_args, **_kwargs):
            from scope_recall.contracts import ContractError

            raise ContractError("STORAGE_UNAVAILABLE", "http_429")

        def judge(self, *_args, **_kwargs):
            return "{}"

    clock = FixedClock()
    core = MemoryCore(CoreConfig(binding), clock=clock)
    core.initialize()
    ctx = TrustedContext(binding, "sess-wk", frozenset({scope}), "human_direct")

    ev = source_event(
        source_event_key="wk-ev-1",
        content="Fresh lexical target: titanium_flange code is 8821.",
        occurred_at="2026-12-06T11:55:00Z",
        recorded_at="2026-12-06T11:55:00Z",
    )
    ev_ref = core.record_event(ctx, ev, scope_id=scope, remaining_seconds=5).event_refs[0].ref
    claim = _accept_claim(
        core,
        ctx,
        scope,
        {
            "kind": "fact",
            "subject": "titanium_flange",
            "predicate": "code",
            "value_text": "8821",
            "conditions": [],
            "statement_kind": "assertion",
            "valid_from": "2026-12-06T11:55:00Z",
            "valid_to": None,
            "evidence_spans": [{"source_ref": ev_ref, "source_revision": 1, "quote": ev["content"]}],
        },
    )
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        conn.execute("DELETE FROM work_items")
        conn.execute(
            "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
            "VALUES('rebuild_projection',?,1,?,'pending','2026-12-06T11:00:00Z')",
            (claim.ref, scope),
        )
        conn.execute(
            "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
            "VALUES('rebuild_projection',?,1,?,'pending','2026-12-06T11:59:00Z')",
            (ev_ref, scope),
        )

    # Case 1: held consolidation skips unresolved entity claim-% and completes event-% lexical indexing.
    receipt = drain_worker(
        core.storage,
        clock,
        ctx,
        config=WorkerConfig(
            owner_id="w-held",
            max_items=1,
            summary_capable=True,
            reflection_capable=True,
            held_work_types=frozenset({"consolidate", "evaluate_candidate"}),
        ),
        consolidation=RateLimitedJudgeModel(),
        remaining_seconds=10.0,
    )
    assert receipt.processed == 1
    assert receipt.completed == 1
    with core.storage.read(ctx) as tx:
        states = dict(
            tx._check()
            .execute("SELECT subject_ref,state FROM work_items WHERE work_type='rebuild_projection'")
            .fetchall()
        )
    assert states == {claim.ref: "pending", ev_ref: "done"}

    # Case 2: mid-round http_429 on consolidate adds summary/reflection/entity to skip_projections immediately.
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        conn.execute("DELETE FROM work_items")
        conn.execute(
            "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
            "VALUES('consolidate',?,1,?,'pending','2026-12-06T11:00:00Z')",
            (ev_ref, scope),
        )
        conn.execute(
            "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
            "VALUES('rebuild_projection',?,1,?,'pending','2026-12-06T11:01:00Z')",
            (claim.ref, scope),
        )
        conn.execute(
            "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
            "VALUES('rebuild_projection',?,1,?,'pending','2026-12-06T11:59:00Z')",
            (ev_ref, scope),
        )

    receipt2 = drain_worker(
        core.storage,
        clock,
        ctx,
        config=WorkerConfig(owner_id="w-429", max_items=2, summary_capable=True, reflection_capable=True),
        consolidation=RateLimitedJudgeModel(),
        remaining_seconds=10.0,
    )
    assert receipt2.processed == 2
    assert receipt2.retried == 1
    assert receipt2.completed == 1
    with core.storage.read(ctx) as tx:
        states2 = dict(
            tx._check()
            .execute("SELECT subject_ref,state FROM work_items WHERE work_type='rebuild_projection'")
            .fetchall()
        )
    assert states2 == {claim.ref: "pending", ev_ref: "done"}

    # Case 3: exhausted pass_call_limit defers summary_parts once (never spinning max_items),
    # skips entity model calls, and still completes lexical event-% work in the same pass.
    from scope_recall.core.summary_storage import close_session, queue_summaries

    judge_calls: list[int] = []

    class ExhaustedPassModel:
        remaining_calls = 0

        def propose(self, *_args, **_kwargs):
            raise AssertionError("propose must not run when remaining_calls == 0")

        def judge(self, *_args, **_kwargs):
            judge_calls.append(1)
            return "{}"

    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        conn.execute("DELETE FROM work_items")
        close_session(tx, ctx.session_id, now=clock.utc_now())
        queue_summaries(tx, now=clock.utc_now())
        summary_row = conn.execute(
            "SELECT w.subject_ref FROM work_items w JOIN summary_parts p ON p.claim_ref=w.subject_ref "
            "WHERE w.work_type='rebuild_projection' AND w.state='pending' LIMIT 1"
        ).fetchone()
        assert summary_row is not None
        summary_ref = summary_row["subject_ref"]
        conn.execute(
            "UPDATE work_items SET available_at='2026-12-06T11:00:00Z' "
            "WHERE work_type='rebuild_projection' AND subject_ref=?",
            (summary_ref,),
        )
        conn.execute(
            "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
            "VALUES('rebuild_projection',?,1,?,'pending','2026-12-06T11:01:00Z')",
            (claim.ref, scope),
        )
        conn.execute(
            "INSERT INTO work_items(work_type,subject_ref,subject_revision,scope_id,state,available_at) "
            "VALUES('rebuild_projection',?,1,?,'pending','2026-12-06T11:02:00Z')",
            (ev_ref, scope),
        )

    receipt3 = drain_worker(
        core.storage,
        clock,
        ctx,
        config=WorkerConfig(owner_id="w-pass-cap", max_items=32, summary_capable=True, reflection_capable=True),
        consolidation=ExhaustedPassModel(),
        remaining_seconds=10.0,
    )
    assert receipt3.processed == 2
    assert receipt3.deferred == 1
    assert receipt3.completed == 1
    assert judge_calls == []
    with core.storage.read(ctx) as tx:
        rows3 = {
            row["subject_ref"]: (row["state"], row["last_error_code"])
            for row in tx._check()
            .execute("SELECT subject_ref,state,last_error_code FROM work_items WHERE work_type='rebuild_projection'")
            .fetchall()
        }
    assert rows3 == {
        summary_ref: ("pending", "pass_call_limit"),
        claim.ref: ("pending", None),
        ev_ref: ("done", None),
    }


def _seed_dead_candidate_evidence(conn, seed_ref: str, cand, *, prefix: str, count: int, observed_at: str) -> None:
    seed_row = dict(conn.execute("SELECT * FROM source_events WHERE event_id=?", (seed_ref,)).fetchone())
    cols = [col for col in seed_row if col != "source_id"]
    col_list = ",".join(cols)
    placeholders = ",".join("?" for _ in cols)
    source_rows = []
    ev_rows = []
    for i in range(count):
        ev_id = f"event-{prefix}-{i}"
        row_copy = dict(seed_row)
        row_copy["event_id"] = ev_id
        row_copy["source_event_key"] = f"{prefix}-key-{i}"
        row_copy["source_group_key"] = f"{prefix}-grp-{i}"
        row_copy["read_blocked"] = 1
        source_rows.append(tuple(row_copy[c] for c in cols))
        ev_rows.append((cand.ref, cand.revision, ev_id, 1, observed_at))
    conn.executemany(f"INSERT INTO source_events({col_list}) VALUES ({placeholders})", source_rows)
    conn.executemany(
        "INSERT OR IGNORE INTO candidate_evidence"
        "(candidate_ref,candidate_revision,source_ref,source_revision,observed_at) VALUES (?,?,?,?,?)",
        ev_rows,
    )


def test_candidate_evidence_sliding_cap_and_dormant_prune_retention(tmp_path):
    from scope_recall.core.schema import _prune_bloated_candidate_evidence

    scope = "scope:cand"
    binding = InstanceBinding("TEST-agent", "TEST-cand", tmp_path / "store", frozenset({scope}), True)
    binding.data_directory.mkdir()
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = TrustedContext(binding, "sess-cand", frozenset({scope}), "human_direct")

    seed_ev = source_event(
        source_event_key="cand-seed",
        origin="tool_observation",
        role="tool",
        content="Redis staging_port reported as 6380.",
        occurred_at="2026-12-01T10:00:00Z",
        recorded_at="2026-12-01T10:00:00Z",
    )
    ctx_tool = replace(ctx, actor_origin="tool_observation")
    seed_ref = core.record_event(ctx_tool, seed_ev, scope_id=scope, remaining_seconds=5).event_refs[0].ref
    cand = _accept_claim(
        core,
        ctx_tool,
        scope,
        {
            "kind": "fact",
            "subject": "redis",
            "predicate": "staging_port",
            "value_text": "6380",
            "conditions": [],
            "statement_kind": "assertion",
            "valid_from": "2026-12-01T10:00:00Z",
            "valid_to": None,
            "evidence_spans": [{"source_ref": seed_ref, "source_revision": 1, "quote": seed_ev["content"]}],
        },
    )
    assert cand.state == "proposed"
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        _seed_dead_candidate_evidence(
            conn, seed_ref, cand, prefix="dead", count=255, observed_at="2026-11-01T00:00:00Z"
        )
        assert (
            conn.execute(
                "SELECT count(*) FROM candidate_evidence WHERE candidate_ref=? AND candidate_revision=?",
                (cand.ref, cand.revision),
            ).fetchone()[0]
            == 256
        )

    # Non-first-hand source stays hard-capped at OFFSET 63.
    asst_ev = source_event(
        source_event_key="cand-asst",
        origin="assistant_visible",
        role="assistant",
        content="Maybe redis staging_port is 6380.",
        occurred_at="2026-12-05T10:00:00Z",
        recorded_at="2026-12-05T10:00:00Z",
    )
    ctx_asst = replace(ctx, actor_origin="assistant_visible")
    asst_ref = core.record_event(ctx_asst, asst_ev, scope_id=scope, remaining_seconds=5).event_refs[0].ref
    with core.storage.write(ctx) as tx:
        assert tx.candidates.observe_source(asst_ref, 1, observed_at="2026-12-05T10:00:00Z").matched == 0

    # First-hand human confirmation matches, slides out a dead row, stays <= 256, and wakes the candidate.
    user_ev = source_event(
        source_event_key="cand-user",
        origin="human_direct",
        role="user",
        content="Confirmed: redis staging_port is 6380.",
        occurred_at="2026-12-06T10:00:00Z",
        recorded_at="2026-12-06T10:00:00Z",
    )
    user_ref = core.record_event(ctx, user_ev, scope_id=scope, remaining_seconds=5).event_refs[0].ref
    with core.storage.write(ctx) as tx:
        user_trig = tx.candidates.observe_source(user_ref, 1, observed_at="2026-12-06T10:00:00Z")
        conn = tx._check(write=True)
        count = conn.execute(
            "SELECT count(*) FROM candidate_evidence WHERE candidate_ref=? AND candidate_revision=?",
            (cand.ref, cand.revision),
        ).fetchone()[0]
        present = conn.execute(
            "SELECT 1 FROM candidate_evidence WHERE candidate_ref=? AND candidate_revision=? AND source_ref=?",
            (cand.ref, cand.revision, user_ref),
        ).fetchone()
        state_row = conn.execute(
            "SELECT processing_state,reason FROM candidate_lifecycle WHERE candidate_ref=? AND candidate_revision=?",
            (cand.ref, cand.revision),
        ).fetchone()
    assert user_trig.matched == 1
    assert count == 256
    assert present is not None
    assert tuple(state_row) == ("pending_evaluation", "new_evidence")

    # Dormant-no-evidence candidates retain 256 rows (not 32) under upgrade_1137 pruning.
    with core.storage.write(ctx) as tx:
        conn = tx._check(write=True)
        conn.execute(
            "UPDATE candidate_lifecycle SET processing_state='archived', reason='dormant_no_evidence' "
            "WHERE candidate_ref=? AND candidate_revision=?",
            (cand.ref, cand.revision),
        )
        _seed_dead_candidate_evidence(
            conn, seed_ref, cand, prefix="extra", count=10, observed_at="2026-10-01T00:00:00Z"
        )
        _prune_bloated_candidate_evidence(conn)
        kept = conn.execute(
            "SELECT count(*) FROM candidate_evidence WHERE candidate_ref=? AND candidate_revision=?",
            (cand.ref, cand.revision),
        ).fetchone()[0]
    assert kept == 256


def test_prepare_recall_render_invokes_recall_packet_current(tmp_path, monkeypatch):
    scope = "scope:render"
    binding = InstanceBinding("TEST-agent", "TEST-render", tmp_path / "store", frozenset({scope}), True)
    binding.data_directory.mkdir()
    core = MemoryCore(CoreConfig(binding))
    core.initialize()
    ctx = TrustedContext(binding, "sess-render", frozenset({scope}), "human_direct")
    ev = source_event(
        source_event_key="ren-1",
        content="Observatory palette is cerulean.",
        occurred_at="2026-12-06T09:00:00Z",
        recorded_at="2026-12-06T09:00:00Z",
    )
    core.record_event(ctx, ev, scope_id=scope, remaining_seconds=5)
    packet = core.recall_packet(
        ctx,
        {
            "protocol_version": "1.1",
            "request_id": "req-ren",
            "query": "Observatory palette cerulean",
            "mode": "current",
            "max_items": 4,
            "budget_tokens": 2048,
        },
        background_without_evidence=False,
    )
    calls = []
    real_current = core.recall_packet_current

    def spy_current(context, pkt):
        calls.append(pkt["request_id"])
        return real_current(context, pkt)

    monkeypatch.setattr(core, "recall_packet_current", spy_current)
    prep = core.prepare_recall_render(ctx, packet)
    assert prep.render_ref is not None
    assert calls == ["req-ren"]


def test_multiturn_episode_and_remaining_read_surfaces_enforce_full_private_and_collection_toctou(tmp_path):
    from scope_recall.contracts import ContractError
    from scope_recall.core import private
    from scope_recall.core.restore import InstallationMaintenance
    from scope_recall.core.retrieval import CollectionQuery
    from scope_recall.core.retrieval_storage import scope_digest

    scope = "scope:eppriv"
    proj_priv = str(tmp_path / "proj-priv")
    proj_pub = str(tmp_path / "proj-pub")
    Path(proj_priv).mkdir()
    Path(proj_pub).mkdir()
    binding = InstanceBinding("TEST-agent", "TEST-eppriv", tmp_path / "store", frozenset({scope}), True)
    binding.data_directory.mkdir()

    class FixedClock:
        def __init__(self) -> None:
            self._mono = 10.0

        def utc_now(self) -> str:
            return "2026-12-06T12:00:00Z"

        def monotonic(self) -> float:
            self._mono += 0.001
            return self._mono

    clock = FixedClock()
    core = MemoryCore(CoreConfig(binding), clock=clock)
    core.initialize()
    ctx_priv = TrustedContext(
        binding, "sess-shared", frozenset({scope}), "human_direct", project_root=proj_priv, task_anchor="task-1"
    )
    ctx_pub = TrustedContext(
        binding, "sess-shared", frozenset({scope}), "human_direct", project_root=proj_pub, task_anchor="task-1"
    )
    ctx_other = TrustedContext(binding, "sess-other", frozenset({scope}), "human_direct", project_root=proj_pub)

    ev1 = source_event(
        source_event_key="ep-key-1",
        content="Private project decision: reactor_coolant is helium.",
        occurred_at="2026-12-06T10:00:00Z",
        recorded_at="2026-12-06T10:00:00Z",
    )
    ev1_ref = core.record_event(ctx_priv, ev1, scope_id=scope, remaining_seconds=5).event_refs[0].ref
    ev2 = source_event(
        source_event_key="ep-key-2",
        content="Follow-up note in public project.",
        occurred_at="2026-12-06T10:05:00Z",
        recorded_at="2026-12-06T10:05:00Z",
    )
    core.record_event(ctx_pub, ev2, scope_id=scope, remaining_seconds=5)
    claim = _accept_claim(
        core,
        ctx_priv,
        scope,
        {
            "kind": "decision",
            "subject": "reactor_coolant",
            "predicate": "medium",
            "value_text": "helium",
            "conditions": [],
            "statement_kind": "decision",
            "valid_from": "2026-12-06T10:00:00Z",
            "valid_to": None,
            "evidence_spans": [{"source_ref": ev1_ref, "source_revision": 1, "quote": ev1["content"]}],
        },
    )
    ep = core.episodes(ctx_other)[0]
    assert ep.revision >= 2

    # 1. Collection TOCTOU: open full private on proj_priv right after recall_pipeline.collection returns.
    real_collection = core.recall_pipeline.collection
    opened = {"done": False}

    def racing_collection(search_context, query, cursor):
        page = real_collection(search_context, query, cursor)
        if not opened["done"]:
            opened["done"] = True
            private.open_interval(core.storage, clock, ctx_other, target="project", project=proj_priv, mode="full")
        return page

    core.recall_pipeline.collection = racing_collection
    epoch = core.memory_epoch(ctx_other)
    digest = scope_digest(ctx_other)
    page = core.collection(
        ctx_other, CollectionQuery("claim", page_size=10, memory_epoch=epoch, scope_digest=digest, mode="history")
    )
    core.recall_pipeline.collection = real_collection
    assert page.items == ()
    assert page.coverage == "partial"

    # 2. Steady-state: multi-turn episode rev>=2 + source_by_event_key + claim_history + episodes all blocked.
    with pytest.raises(ContractError) as ep_exc:
        core.inspect_object(ctx_other, ep.ref)
    assert ep_exc.value.code == "SOURCE_MISSING"
    assert core.episodes(ctx_other) == ()
    assert core.source_by_event_key(ctx_other, "ep-key-1") is None
    assert core.claim_history(ctx_other, claim.ref) == ()

    # 3. Owner authority still inspects the multi-turn episode during full private mode.
    owner = InstallationMaintenance(ctx_other)
    assert core.inspect_object(ctx_other, ep.ref, owner_authority=owner).value is not None
