"""Identifier spelling affects lookup, evidence checks and comparison coverage."""

from dataclasses import replace

import pytest
from scope_recall.core.recall_channels import _corpus_term_stats
from scope_recall.core.recall_gatekeeper import GatekeeperVerdict
from scope_recall.core.recall_needs import unmet_needs
from scope_recall.core.recall_policy import hard_identifiers, identifiers_compatible
from scope_recall.core.retrieval import RetrievedObject, SearchContext
from test_recall_admission import _accept_claim, _app, _candidate, _capture, _claim_proposal, recall
from v11_support import recall_request, source_event


@pytest.mark.parametrize("name", ["F-8821", "SKU_5401", "glm-5.3-flash", "192.0.2.44", "H100"])
def test_identifier_in_a_sentence_keeps_its_full_spelling(name):
    assert hard_identifiers(f"请确认 {name}.") == {name.casefold()}


def test_identifier_boundaries_do_not_turn_dates_units_or_prose_into_codes():
    assert not hard_identifiers("top 5, 10min, 500ms. 2026-09-05 192.0.2 256.12.3.4 90210")
    assert identifiers_compatible("H-100 配置", "H100 采用方案甲。")
    assert identifiers_compatible("H100 配置", "H_100 采用方案甲。")
    assert not identifiers_compatible("F-8821", "F-8822")
    assert not identifiers_compatible("glm-5.3-flash", "glm5.3-pro")
    assert not identifiers_compatible("AB-712-v2", "AB-712-v-2")
    assert not identifiers_compatible("AX-12.3.4.5", "BX-12.3.4.5")
    assert not identifiers_compatible("192.0.2.44", "192.0.2.45")


def test_model_lookup_preserves_the_requested_identifier_across_sessions(tmp_path):
    core, ctx, _ = _app(tmp_path)
    expected = _capture(core, ctx, "TEST-matching", "F-8821 启动前须等待八分钟。")
    wrong = _capture(core, ctx, "TEST-neighbor", "F-8822 要预热多久？答案是六分钟。")
    sku = _capture(core, ctx, "TEST-warehouse", "SKU5401 校准周期为七天。")
    reader = replace(ctx, session_id="TEST-reader")
    for mode in ("auto", "current", "history"):
        for query in ("F-8821 要预热多久", "F8821", "F_8821"):
            refs = {item.ref for item in recall(core, reader, mode=mode, query=query).items}
            assert expected.ref in refs
            assert wrong.ref not in refs
        found = recall(core, reader, mode=mode, query="SKU-5401")
        assert {item.ref for item in found.items} == {sku.ref}
    packet = core.recall_packet(reader, recall_request(query="F-8821 要预热多久"))
    assert {item["ref"] for item in packet["items"]} == {expected.ref}


def test_one_source_with_multiple_spellings_gets_one_hit(tmp_path):
    core, ctx, _ = _app(tmp_path)
    _capture(core, ctx, "TEST-repeat", "AB-712、AB712 与 AB_712 均指同一设备。")
    search = SearchContext.from_request(recall_request(query="AB-712"), ctx, now=core.clock.utc_now(), deadline=999)
    with core.storage.read(ctx) as tx:
        (hit,) = core.recall_pipeline.storage_reader.lexical(tx, search, limit=4)
    assert hit.matched_query_terms == ("ab-712",)
    assert hit.lexical_score == 1


def test_claim_lookup_uses_the_same_spelling_as_event_lookup(tmp_path):
    core, ctx, _ = _app(tmp_path)
    source = _capture(core, ctx, "TEST-claim", "AB-712 配置 蓝色。")
    proposal = _claim_proposal(source, value="蓝色")
    proposal["subject"] = "AB-712"
    claim = _accept_claim(core, ctx, proposal)
    for query in ("AB-712", "AB712", "AB_712 配置"):
        search = SearchContext.from_request(recall_request(query=query), ctx, now=core.clock.utc_now(), deadline=999)
        with core.storage.read(ctx) as tx:
            hits = core.recall_pipeline.storage_reader.claims(tx, search, limit=4)
        assert [hit.ref for hit in hits] == [claim.ref]


def test_identifier_frequency_counts_each_source_once_in_a_large_store(tmp_path):
    core, ctx, _ = _app(tmp_path)
    _capture(core, ctx, "TEST-dual", "AB-712 同时标作 AB712。")
    _capture(core, ctx, "TEST-single", "AB712 校准完成。")
    for index in range(62):
        _capture(core, ctx, f"TEST-filler-{index}", f"无关记录 {index}")
    with core.storage.read(ctx) as tx:
        counts, size = _corpus_term_stats(tx, "AB_712")
    assert size == 64
    assert counts["ab_712"] == 2


def _event(ref, content):
    return RetrievedObject(
        ref, 1, "event", content, "human_direct", "current", "trusted scope", (f"{ref}@1",), "direct_report", True
    )


def test_reason_must_name_the_same_identifier_in_its_own_clause():
    question = "为什么 H-100？"
    same = _event("event-a", "H100 因为散热问题延期。")
    other = _event("event-b", "H_100 原因未知；H200 因为散热问题延期。")
    assert "reason_evidence" not in unmet_needs(question, (same,))
    assert "reason_evidence" in unmet_needs(question, (other,))


def test_comparison_needs_distinct_numbers_even_when_their_join_changes():
    left, repeated, right = _event("event-a", "H100"), _event("event-b", "H_100"), _event("event-c", "H-200")
    assert "comparison_second_side" in unmet_needs("比较 H-100 和 H200", (left, repeated))
    assert "comparison_second_side" not in unmet_needs("比较 H-100 和 H200", (left, right))


def test_visible_literal_precedes_spelling_fallback_even_with_a_strong_vector(tmp_path):
    core, ctx, vectors = _app(tmp_path)
    first = _capture(core, ctx, "TEST-mug", "目录中 PW-837 对应蓝色杯子。")
    other = _capture(core, ctx, "TEST-card", "目录中 PW837 对应红色卡片。")
    reader = replace(ctx, session_id="TEST-reader")
    for name, wanted, distractor in (("PW-837", first, other), ("PW837", other, first)):
        vectors.candidates = (_candidate(distractor, score=0.99), _candidate(wanted, score=0.94))
        for mode in ("auto", "current", "history"):
            result = recall(core, reader, query=name, mode=mode)
            assert {item.ref for item in result.items} == {wanted.ref}
        packet = core.recall_packet(reader, recall_request(query=name))
        assert {item["ref"] for item in packet["items"]} == {wanted.ref}


def test_injected_literal_spelling_does_not_release_a_competing_device(tmp_path, monkeypatch):
    from scope_recall.core import session_brief

    core, ctx, vectors = _app(tmp_path)
    literal = _capture(core, ctx, "TEST-literal-device", "NX-9320 的固件版本为二点一。")
    other = _capture(core, ctx, "TEST-other-device", "NX9320 的固件版本为三点二。")
    reader = replace(ctx, session_id="TEST-reader")
    vectors.candidates = (_candidate(other, score=0.99), _candidate(literal, score=0.94))
    monkeypatch.setattr(
        session_brief,
        "recall_already_injected",
        lambda _tx, _search, candidate: candidate.ref == literal.ref,
    )
    result = recall(core, reader, query="NX-9320", mode="auto")
    assert not result.items
    assert "identifier_ambiguous" not in result.gaps


def test_ambiguous_third_spelling_cannot_assert_either_catalog_item(tmp_path):
    core, ctx, _ = _app(tmp_path)
    left = _capture(core, ctx, "TEST-left", "PW-837 是蓝色杯子。")
    right = _capture(core, ctx, "TEST-right", "PW837 是红色卡片。")
    reader = replace(ctx, session_id="TEST-reader")
    result = recall(core, reader, query="PW_837", mode="auto")
    assert not result.items
    assert "identifier_ambiguous" in result.gaps
    comparison = recall(core, reader, query="比较 PW-837 和 PW837", mode="current")
    assert {item.ref for item in comparison.items} == {left.ref, right.ref}
    assert "comparison_second_side" not in comparison.unmet_needs


def test_spelling_resolution_uses_the_readers_time_window(tmp_path):
    core, ctx, _ = _app(tmp_path)
    older = _capture(core, ctx, "TEST-old", "JX904 对应灰色。", occurred_at="2026-09-01T08:00:00Z")
    now = _capture(core, ctx, "TEST-new", "JX-904 对应黑色。", occurred_at="2026-09-05T08:00:00Z")
    reader = replace(ctx, session_id="TEST-reader")
    then = recall(core, reader, query="JX-904", mode="as_of", as_of="2026-09-02T00:00:00Z")
    assert {item.ref for item in then.items} == {older.ref}
    current = recall(core, reader, query="JX-904", mode="current")
    assert {item.ref for item in current.items} == {now.ref}


def test_many_repetitions_cannot_make_a_competing_spelling_disappear(tmp_path):
    core, ctx, _ = _app(tmp_path)
    older = _capture(core, ctx, "TEST-watch", "HM-530 对应手表。", occurred_at="2026-09-01T09:00:00Z")
    for index in range(52):
        _capture(core, ctx, f"TEST-shoes-{index}", f"HM530 对应登山鞋，库存批次 {index}。")
    reader = replace(ctx, session_id="TEST-reader")
    for mode in ("auto", "current"):
        ambiguous = recall(core, reader, query="HM_530", mode=mode)
        assert not ambiguous.items and "identifier_ambiguous" in ambiguous.gaps
        exact = recall(core, reader, query="HM-530", mode=mode, max_items=1)
        assert [item.ref for item in exact.items] == [older.ref]
    request = recall_request(query="比较 HM-530 和 HM530", mode="current")
    search = SearchContext.from_request(request, reader, now=core.clock.utc_now(), deadline=999)
    with core.storage.read(reader) as tx:
        hits = core.recall_pipeline.storage_reader.lexical(tx, search, limit=2)
    assert len(hits) == 2 and older.ref in {item.ref for item in hits}


def test_claim_limit_reserves_evidence_of_a_second_spelling(tmp_path):
    core, ctx, _ = _app(tmp_path)
    expected = {}
    for index, name in enumerate(("MN-715", "MN715", "MN715", "MN715", "MN715")):
        core.clock.now = f"2026-09-06T12:00:0{index}Z"
        predicate = f"属性{index}"
        source = _capture(core, ctx, f"TEST-attribute-{index}", f"{name} {predicate} 绿色。")
        claim = _claim_proposal(source, value="绿色", predicate=predicate)
        claim["subject"] = name
        receipt = _accept_claim(core, ctx, claim)
        assert receipt.state == "active"
        expected[receipt.ref] = name
    search = SearchContext.from_request(
        recall_request(query="MN_715", mode="current"), ctx, now=core.clock.utc_now(), deadline=999
    )
    with core.storage.read(ctx) as tx:
        hits = core.recall_pipeline.storage_reader.claims(tx, search, limit=2)
    assert len(hits) == 2 and {expected[item.ref] for item in hits} == {"MN-715", "MN715"}


def test_an_invisible_literal_cannot_hide_a_visible_fallback(tmp_path):
    core, ctx, _ = _app(tmp_path)
    public = _capture(core, replace(ctx, project_id="TEST-public"), "TEST-public", "RD235 配置为白色。")
    private = _capture(core, replace(ctx, project_id="TEST-private"), "TEST-private", "RD-235 配置为黑色。")
    public_reader = replace(ctx, session_id="TEST-reader", project_id="TEST-public")
    private_reader = replace(ctx, session_id="TEST-reader", project_id="TEST-private")
    for mode in ("current", "auto"):
        result = recall(core, public_reader, query="RD-235", mode=mode)
        assert {item.ref for item in result.items} == {public.ref}
        assert "identifier_ambiguous" not in result.gaps
        other = recall(core, private_reader, query="RD-235", mode=mode)
        assert {item.ref for item in other.items} == {private.ref}


def test_literal_survives_a_one_item_lexical_pool(tmp_path):
    core, ctx, _ = _app(tmp_path)
    first = _capture(core, ctx, "TEST-first", "KH-820 每隔七天检查。", occurred_at="2026-09-01T12:00:00Z")
    _capture(core, ctx, "TEST-second", "KH820 的检查周期是多少？三天。")
    request = recall_request(query="KH-820 的检查周期是多少")
    search = SearchContext.from_request(request, ctx, now=core.clock.utc_now(), deadline=999)
    with core.storage.read(ctx) as tx:
        (hit,) = core.recall_pipeline.storage_reader.lexical(tx, search, limit=1)
    assert hit.ref == first.ref


def test_claim_prefix_and_final_packet_keep_the_same_literal(tmp_path):
    core, ctx, _ = _app(tmp_path)
    items = {}
    for name, value in (("LC-317", "橙色"), ("LC317", "绿色")):
        fact = _capture(core, ctx, "TEST-fact-" + name, f"{name} 配置 {value}。")
        proposal = _claim_proposal(fact, value=value)
        proposal["subject"] = name
        items[name] = (fact.ref, _accept_claim(core, ctx, proposal).ref)
    reader = replace(ctx, session_id="TEST-reader")
    for name, (event_ref, claim_ref) in items.items():
        for query in (name, name + " 配置"):
            request = recall_request(query=query, mode="current")
            search = SearchContext.from_request(request, reader, now=core.clock.utc_now(), deadline=999)
            with core.storage.read(reader) as tx:
                (first,) = core.recall_pipeline.storage_reader.claims(tx, search, limit=1)
            assert first.ref == claim_ref
            packet = core.recall_packet(reader, request)
            assert {item["ref"] for item in packet["items"]} == {event_ref, claim_ref}


def test_reason_and_comparison_bind_each_literal_only_once():
    first = _event("event-a", "KM-421 的停用原因未知。")
    peer = _event("event-b", "KM421 因为散热问题停用。")
    assert "reason_evidence" in unmet_needs("为什么 KM-421 停用？", (first, peer))
    assert "reason_evidence" not in unmet_needs("为什么 KM421 停用？", (first, peer))
    assert "comparison_second_side" in unmet_needs("比较 KM-421 和 KM421", (first,))
    assert "comparison_second_side" not in unmet_needs("比较 KM-421 和 KM421", (first, peer))


class _RecordingGatekeeper:
    """Keep ranking views and approve every candidate sent for judgment."""

    def __init__(self):
        self.candidates = []

    def evaluate(self, request, *, remaining_seconds):
        self.candidates.extend(request.candidates)
        return GatekeeperVerdict("local_onnx", tuple(item.key for item in request.candidates))


def _say(core, ctx, key, content, *, assistant=False, when):
    origin, role = ("assistant_visible", "assistant") if assistant else ("human_direct", "user")
    event = source_event(
        source_event_key=key, origin=origin, role=role, content=content, occurred_at=when, recorded_at=when
    )
    receipt = core.record_event(
        replace(ctx, actor_origin=origin), event, scope_id=next(iter(ctx.allowed_scope_ids)), remaining_seconds=10
    )
    assert receipt.durability == "persisted"
    return core.source(ctx, receipt.event_refs[0].ref, 1)


def _gate_app(tmp_path):
    core, ctx, _ = _app(tmp_path)
    gatekeeper = _RecordingGatekeeper()
    core.recall_pipeline.gatekeeper = gatekeeper
    return core, ctx, gatekeeper


def test_identifier_answer_keeps_its_question_for_the_gatekeeper(tmp_path):
    core, ctx, gatekeeper = _gate_app(tmp_path)
    question = _say(core, ctx, "TEST-ask", "请核对测试机的公网地址。", when="2026-09-05T12:00:00Z")
    answer = _say(
        core,
        ctx,
        "TEST-answer",
        "测试机位于洛杉矶机房，专项编号 F-8821，公网地址已核实。",
        assistant=True,
        when="2026-09-05T12:00:12Z",
    )
    other_question = _say(
        core,
        replace(ctx, session_id="TEST-other-turn"),
        "TEST-other-ask",
        "请核对备用测试机的地址。",
        when="2026-09-05T12:01:00Z",
    )
    reader = replace(ctx, session_id="TEST-reader")
    result = recall(core, reader, query="测试机 洛杉矶 F-8821", mode="auto")
    assert {item.ref for item in result.items} == {answer.ref}
    assert other_question.ref not in {item.ref for item in result.items}
    assert _candidate(question).key not in {item.key for item in gatekeeper.candidates}
    views = [item.text_view for item in gatekeeper.candidates if item.key == _candidate(answer).key]
    assert views
    assert all(question.event["content"] in view for view in views)
    assert all(other_question.event["content"] not in view for view in views)
    assert all("洛杉矶" in view and "F-8821" in view for view in views)


def test_unrelated_identifier_does_not_admit_the_answer_or_its_question(tmp_path):
    core, ctx, gatekeeper = _gate_app(tmp_path)
    question = _say(core, ctx, "TEST-ask", "请核对测试机的公网地址。", when="2026-09-05T12:00:00Z")
    answer = _say(
        core,
        ctx,
        "TEST-answer",
        "测试机位于洛杉矶机房，专项编号 F-8821。",
        assistant=True,
        when="2026-09-05T12:00:12Z",
    )
    reader = replace(ctx, session_id="TEST-reader")
    result = recall(core, reader, query="测试机 洛杉矶 F-8822", mode="auto")
    refs = {item.ref for item in result.items}
    keys = {item.key for item in gatekeeper.candidates}
    assert answer.ref not in refs and question.ref not in refs
    assert _candidate(answer).key not in keys and _candidate(question).key not in keys


def test_conflicting_prompt_identifier_keeps_the_answer_but_not_its_question(tmp_path):
    core, ctx, gatekeeper = _gate_app(tmp_path)
    question = _say(core, ctx, "TEST-ask", "请核对 F-8822 测试机的公网地址。", when="2026-09-05T12:00:00Z")
    answer = _say(
        core,
        ctx,
        "TEST-answer",
        "F-8821 测试机位于洛杉矶机房，公网地址已核实。",
        assistant=True,
        when="2026-09-05T12:00:12Z",
    )
    reader = replace(ctx, session_id="TEST-reader")
    result = recall(core, reader, query="测试机 洛杉矶 F-8821", mode="auto")
    refs = {item.ref for item in result.items}
    assert answer.ref in refs
    assert question.ref not in refs
    assert _candidate(question).key not in {item.key for item in gatekeeper.candidates}
    views = [item.text_view for item in gatekeeper.candidates if item.key == _candidate(answer).key]
    assert views
    assert all(question.event["content"] not in view for view in views)
    assert all("洛杉矶" in view and "F-8821" in view for view in views)
